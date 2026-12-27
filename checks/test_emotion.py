import unittest

from campuspause.agent import Assistant, workspace
from campuspause.emotion import apply_score
from campuspause.remote import DeepSeek
from checks.test_remote import intent, response, scored


class EmotionLoop(unittest.TestCase):
    def test_dialogue_scores_fill_subjective_fields_before_the_network_runs(self):
        ctx = workspace("personal", day="2026-12-24")
        ctx["diary"] = [dict(day="2026-12-23", q4=2, q2=2, q6_7=2, q6_6=3)]
        ctx["settings"]["mode"] = "full"

        def api(payload):
            if payload["messages"][0]["content"].startswith("你在每次回复前"):
                return response(
                    dict(emotion=2, focus=3, feeling="tired", mood="down", about="yesterday", note="昨天很累")
                )
            if "tools" in payload:
                return intent(
                    "plan_activity", start="17:00", end="18:00", use=["forecast_energy"]
                )
            body = __import__("json").loads(payload["messages"][-1]["content"])
            facts = body.get("facts") or {}
            text = f"可以先{facts['主选']}，安排{facts['时长']}，预计{facts['返回']}回来。"
            if "备选" in facts:
                text += f"也可以{facts['备选']}，{facts['备返']}回来。"
            return response({"id": body["id"], "text": text})

        turn = Assistant(provider=DeepSeek(transport=api)).send(ctx, "昨天挺累的，17:00 到 18:00 想自习")
        self.assertEqual(ctx["diary"][0]["q5"], 2)
        self.assertEqual(ctx["diary"][0]["q3"], 3)
        self.assertEqual(turn["emotion"]["about"], "yesterday")
        self.assertIsNotNone(turn["energy"])
        self.assertEqual(turn["energy"]["mode"], "full")

    def test_feedback_updates_the_current_emotion_state(self):
        ctx = workspace("steady")
        bot = Assistant()
        bot.send(ctx, "16:00 到 17:00 想自习")
        bot.confirm(ctx, ctx["current"], "tired", confirmed=True)
        self.assertEqual(ctx["emotion"]["feeling"], "tired")
        self.assertEqual(ctx["facts"]["feeling"], "tired")

    def test_missing_emotion_evidence_does_not_invent_a_score(self):
        ctx = workspace("personal", day="2026-12-24")
        ctx["diary"] = [dict(day="2026-12-23", q4=2, q2=2, q6_7=2, q6_6=3)]
        ctx["settings"]["mode"] = "full"

        def api(payload):
            if payload["messages"][0]["content"].startswith("你在每次回复前"):
                return response(
                    dict(emotion=None, focus=None, feeling="unknown", mood=None, about="today", note="依据不足")
                )
            if "tools" in payload:
                return intent("listen", reply="我在听。")
            raise AssertionError("listen should not compose")

        turn = Assistant(provider=DeepSeek(transport=api)).send(ctx, "先听我说就好")
        self.assertEqual(turn["kind"], "listen")
        self.assertNotIn("q5", ctx["diary"][0])
        self.assertNotIn("q3", ctx["diary"][0])
        self.assertIsNone(ctx.get("emotion"))

    def test_live_app_without_a_key_asks_for_setup(self):
        turn = Assistant(live=True).send(workspace("personal"), "现在有 40 分钟")
        self.assertEqual(turn["kind"], "setup")
        self.assertIn(".env", turn["reply"])
