import os
import unittest

from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import ActorConfig, OptimizerConfig, SelfDistillationConfig


class TestSelfDistillationConfig(unittest.TestCase):
    """Test the SelfDistillationConfig dataclass and its wiring into ActorConfig/actor.yaml.

    Values track lasgroup/SDPO's reference config (dataclass fallback defaults differ from the
    actor.yaml experiment values, e.g. dataclass alpha=0.0 vs yaml alpha=0.5).
    """

    def test_dataclass_defaults(self):
        config = SelfDistillationConfig()
        self.assertTrue(config.full_logit_distillation)
        self.assertEqual(config.alpha, 0.0)
        self.assertEqual(config.teacher_regularization, "ema")
        self.assertEqual(config.teacher_update_rate, 0.05)
        self.assertIsNone(config.distillation_topk)
        self.assertTrue(config.distillation_add_tail)
        self.assertIsNone(config.is_clip)

    def test_invalid_teacher_regularization_raises(self):
        with self.assertRaises(ValueError) as cm:
            SelfDistillationConfig(teacher_regularization="bogus")
        self.assertIn("teacher_regularization must be one of", str(cm.exception))

    def test_invalid_alpha_raises(self):
        for bad in (1.5, -0.1):
            with self.assertRaises(ValueError) as cm:
                SelfDistillationConfig(alpha=bad)
            self.assertIn("alpha must be in", str(cm.exception))

    def test_invalid_teacher_update_rate_raises(self):
        with self.assertRaises(ValueError) as cm:
            SelfDistillationConfig(teacher_update_rate=1.5)
        self.assertIn("teacher_update_rate must be in", str(cm.exception))

    def test_invalid_distillation_topk_raises(self):
        with self.assertRaises(ValueError) as cm:
            SelfDistillationConfig(distillation_topk=0)
        self.assertIn("distillation_topk must be a positive integer", str(cm.exception))

    def test_invalid_is_clip_raises(self):
        with self.assertRaises(ValueError) as cm:
            SelfDistillationConfig(is_clip=-1.0)
        self.assertIn("is_clip must be positive", str(cm.exception))

    def test_actor_config_has_self_distillation(self):
        optim = OptimizerConfig(lr=0.1)
        config = ActorConfig(
            strategy="fsdp",
            use_dynamic_bsz=True,
            ppo_micro_batch_size=None,
            ppo_micro_batch_size_per_gpu=None,
            optim=optim,
            rollout_n=1,
        )
        self.assertIsInstance(config.self_distillation, SelfDistillationConfig)
        self.assertEqual(config.self_distillation.teacher_regularization, "ema")

    def test_actor_yaml_self_distillation_values(self):
        """Load actor.yaml via Hydra and confirm self_distillation resolves with the yaml values."""
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(config_dir=os.path.abspath("verl/trainer/config/actor")):
            cfg = compose(config_name="actor", overrides=["strategy=fsdp", "ppo_micro_batch_size_per_gpu=128"])

        config = omega_conf_to_dataclass(cfg)

        self.assertIsInstance(config, ActorConfig)
        self.assertIsInstance(config.self_distillation, SelfDistillationConfig)
        # yaml experiment values (distinct from dataclass fallback defaults)
        self.assertEqual(config.self_distillation.alpha, 0.5)
        self.assertEqual(config.self_distillation.distillation_topk, 100)
        self.assertEqual(config.self_distillation.is_clip, 2)

    def test_sdpo_loss_mode_settable_via_yaml_override(self):
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(config_dir=os.path.abspath("verl/trainer/config/actor")):
            cfg = compose(
                config_name="actor",
                overrides=[
                    "strategy=fsdp",
                    "ppo_micro_batch_size_per_gpu=128",
                    "policy_loss.loss_mode=sdpo",
                    "self_distillation.teacher_regularization=trust-region",
                ],
            )

        config = omega_conf_to_dataclass(cfg)
        self.assertEqual(config.policy_loss.loss_mode, "sdpo")
        self.assertEqual(config.self_distillation.teacher_regularization, "trust-region")


if __name__ == "__main__":
    unittest.main()
