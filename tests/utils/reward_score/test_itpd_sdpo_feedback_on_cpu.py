import unittest

from verl.utils.reward_score.itpd_sdpo_feedback import (
    MASKED_OPENING_ROUNDS,
    MIN_ROUNDS_FOR_SIGNAL,
    format_feedback_log,
    sdpo_round_mask,
    sdpo_token_mask_from_response_mask,
)


class TestFormatFeedbackLog(unittest.TestCase):
    def test_exact_format(self):
        history = [("A", "A"), ("A", "A"), ("B", "A"), ("A", "B"), ("B", "B")]
        payoffs = [3.0, 3.0, 5.0, 0.0, 1.0]
        log = format_feedback_log(history, payoffs)
        expected = (
            "Post-game log of your last attempt:\n"
            " R1: you C / opp C  (+3)\n"
            " R2: you C / opp C  (+3)\n"
            " R3: you D / opp C  (+5)\n"
            " R4: you C / opp D  ( 0)\n"
            " R5: you D / opp D  (+1)\n"
            "Total: 12.\n"
            "Now replay the 5 rounds to maximize your total:"
        )
        self.assertEqual(log, expected)

    def test_no_prescription_leakage(self):
        """The log must be purely descriptive — never name the optimal action."""
        log = format_feedback_log([("A", "A"), ("B", "A")], [3.0, 5.0])
        for banned in ("should", "optimal", "best", "instead", "better to"):
            self.assertNotIn(banned, log.lower())

    def test_unparsed_agent_round(self):
        log = format_feedback_log([("A", "A"), (None, "A"), ("B", "B")], [3.0, 0.0, 1.0])
        self.assertIn("R2: you ? / opp C", log)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            format_feedback_log([("A", "A")], [3.0, 3.0])


class TestSdpoRoundMask(unittest.TestCase):
    def test_masks_opening_rounds(self):
        self.assertEqual(sdpo_round_mask(5), [False, False, True, True, True])

    def test_short_episode_fully_masked(self):
        self.assertEqual(sdpo_round_mask(2), [False, False])
        self.assertEqual(sdpo_round_mask(1), [False])

    def test_min_rounds_constant(self):
        self.assertEqual(MIN_ROUNDS_FOR_SIGNAL, MASKED_OPENING_ROUNDS + 1)


class TestSdpoTokenMask(unittest.TestCase):
    def test_masks_first_two_agent_runs(self):
        # | R1 | obs | R2 | obs | R3 | obs | R4 |
        rm = [1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1]
        out = sdpo_token_mask_from_response_mask(rm, masked_opening_rounds=2)
        self.assertEqual(out, [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1])

    def test_short_episode_fully_masked(self):
        rm = [1, 1, 0, 0, 1, 1]  # only 2 agent rounds
        self.assertEqual(sdpo_token_mask_from_response_mask(rm, 2), [0, 0, 0, 0, 0, 0])

    def test_three_rounds_keeps_last(self):
        rm = [1, 0, 1, 0, 1, 1]
        self.assertEqual(sdpo_token_mask_from_response_mask(rm, 2), [0, 0, 0, 0, 1, 1])

    def test_observation_tokens_stay_zero(self):
        rm = [1, 1, 1, 0, 0, 0, 1, 1]
        out = sdpo_token_mask_from_response_mask(rm, 0)  # mask nothing by round
        # with 0 opening rounds masked, output equals the response_mask itself
        self.assertEqual(out, rm)

    def test_accepts_tensor_like(self):
        class _Faketensor:
            def __init__(self, data):
                self._data = data

            def tolist(self):
                return self._data

        rm = _Faketensor([1, 1, 0, 1, 1])
        self.assertEqual(sdpo_token_mask_from_response_mask(rm, 1), [0, 0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
