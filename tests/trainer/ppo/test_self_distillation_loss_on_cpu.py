import unittest
from dataclasses import dataclass
from typing import Optional

import torch

from verl.trainer.ppo.core_algos import compute_self_distillation_loss


@dataclass
class _FakeSelfDistillationConfig:
    """Minimal stand-in for SelfDistillationConfig with the fields the loss reads."""

    full_logit_distillation: bool = True
    distillation_topk: Optional[int] = None
    distillation_add_tail: bool = True
    alpha: float = 0.5
    is_clip: Optional[float] = None


class TestSelfDistillationLoss(unittest.TestCase):
    """Verify the ported SDPO self-distillation loss's gradient direction, masking, and (in the
    ema config) architectural teacher detachment.

    The function is ported verbatim from lasgroup/SDPO; these tests pin the properties that
    matter for the ItPdSdpo experiment:
      - full-logit KL/JSD path pushes the student toward the teacher.
      - self_distillation_mask (per-episode round mask) zeroes both loss and gradient for
        masked rounds, so a fully-masked short episode contributes exactly 0.
      - teacher_all_log_probs passed in already-detached (as the ema teacher's are, being
        produced under torch.no_grad()) receive no gradient.
    """

    def _log_probs(self, logits):
        return torch.log_softmax(logits, dim=-1)

    def test_full_logit_gradient_pushes_student_toward_teacher(self):
        vocab = 4
        student_logits = torch.zeros(1, 1, vocab, requires_grad=True)  # uniform prior
        teacher_logits = torch.tensor([[[5.0, 0.0, 0.0, 0.0]]])  # teacher favors token 0

        student_all = self._log_probs(student_logits)
        teacher_all = self._log_probs(teacher_logits).detach()
        response_mask = torch.ones(1, 1)

        loss, _ = compute_self_distillation_loss(
            student_log_probs=torch.zeros(1, 1),  # unused on full-logit path
            teacher_log_probs=torch.zeros(1, 1),
            response_mask=response_mask,
            self_distillation_config=_FakeSelfDistillationConfig(alpha=1.0),
            student_all_log_probs=student_all,
            teacher_all_log_probs=teacher_all,
        )
        loss.backward()

        # Negative grad on token 0's logit => descent increases it => student pushed toward teacher.
        self.assertLess(student_logits.grad[0, 0, 0].item(), 0.0)
        for k in (1, 2, 3):
            self.assertGreater(student_logits.grad[0, 0, k].item(), 0.0)

    def test_fully_masked_episode_contributes_zero(self):
        vocab = 4
        student_logits = torch.zeros(1, 2, vocab, requires_grad=True)
        teacher_logits = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]]])

        student_all = self._log_probs(student_logits)
        teacher_all = self._log_probs(teacher_logits).detach()
        response_mask = torch.ones(1, 2)
        self_distillation_mask = torch.zeros(1)  # per-sequence mask; unsqueezed inside the loss

        loss, _ = compute_self_distillation_loss(
            student_log_probs=torch.zeros(1, 2),
            teacher_log_probs=torch.zeros(1, 2),
            response_mask=response_mask,
            self_distillation_config=_FakeSelfDistillationConfig(alpha=1.0),
            student_all_log_probs=student_all,
            teacher_all_log_probs=teacher_all,
            self_distillation_mask=self_distillation_mask,
        )
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.all(student_logits.grad == 0.0))

    def test_per_token_mask_isolates_unmasked_rounds(self):
        """SanctGym divergence: a per-token (batch, response_len) self_distillation_mask masks
        opening-round tokens while training later-round tokens of the same episode."""
        vocab = 4
        student_logits = torch.zeros(1, 2, vocab, requires_grad=True)
        teacher_logits = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]]])
        student_all = self._log_probs(student_logits)
        teacher_all = self._log_probs(teacher_logits).detach()
        per_token_mask = torch.tensor([[0.0, 1.0]])  # round 1 (token 0) masked, round 2 not

        loss, _ = compute_self_distillation_loss(
            student_log_probs=torch.zeros(1, 2),
            teacher_log_probs=torch.zeros(1, 2),
            response_mask=torch.ones(1, 2),
            self_distillation_config=_FakeSelfDistillationConfig(alpha=1.0),
            student_all_log_probs=student_all,
            teacher_all_log_probs=teacher_all,
            self_distillation_mask=per_token_mask,
        )
        loss.backward()
        self.assertTrue(torch.all(student_logits.grad[0, 0] == 0.0))
        self.assertFalse(torch.all(student_logits.grad[0, 1] == 0.0))

    def test_per_sequence_mask_still_broadcasts(self):
        """Reference behavior preserved: a per-sequence (batch,) mask broadcasts across tokens."""
        vocab = 4
        student_logits = torch.zeros(1, 2, vocab, requires_grad=True)
        teacher_logits = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]]])
        loss, _ = compute_self_distillation_loss(
            student_log_probs=torch.zeros(1, 2),
            teacher_log_probs=torch.zeros(1, 2),
            response_mask=torch.ones(1, 2),
            self_distillation_config=_FakeSelfDistillationConfig(alpha=1.0),
            student_all_log_probs=self._log_probs(student_logits),
            teacher_all_log_probs=self._log_probs(teacher_logits).detach(),
            self_distillation_mask=torch.zeros(1),  # (batch,) -> whole sequence masked
        )
        self.assertEqual(loss.item(), 0.0)

    def test_all_alpha_values_finite(self):
        vocab = 5
        student_logits = torch.randn(2, 3, vocab)
        teacher_logits = torch.randn(2, 3, vocab)
        student_all = self._log_probs(student_logits)
        teacher_all = self._log_probs(teacher_logits).detach()
        response_mask = torch.ones(2, 3)

        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            loss, _ = compute_self_distillation_loss(
                student_log_probs=torch.zeros(2, 3),
                teacher_log_probs=torch.zeros(2, 3),
                response_mask=response_mask,
                self_distillation_config=_FakeSelfDistillationConfig(alpha=alpha),
                student_all_log_probs=student_all,
                teacher_all_log_probs=teacher_all,
            )
            self.assertTrue(torch.isfinite(loss), f"non-finite loss at alpha={alpha}")

    def test_non_full_logit_reverse_kl_path(self):
        """The else-branch (full_logit_distillation=False) is REINFORCE-style, alpha must be 1.0."""
        cfg = _FakeSelfDistillationConfig(full_logit_distillation=False, alpha=1.0)
        student_log_probs = torch.tensor([[-0.5, -0.7]], requires_grad=True)
        teacher_log_probs = torch.tensor([[-0.2, -1.2]])
        response_mask = torch.ones(1, 2)

        loss, _ = compute_self_distillation_loss(
            student_log_probs=student_log_probs,
            teacher_log_probs=teacher_log_probs,
            response_mask=response_mask,
            self_distillation_config=cfg,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(student_log_probs.grad)


if __name__ == "__main__":
    unittest.main()
