import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inktrace.align import build_actions, group_actions, pair_frames

WIN = {"x": 100, "y": 200, "w": 1000, "h": 800}


def ev(seq, t, kind, **kw):
    return dict({"type": "event", "seq": seq, "t": t, "kind": kind}, **kw)


def frame(seq, t):
    return {"type": "frame", "seq": seq, "t": t, "file": "frames/%06d.jpg" % seq}


def click(seq, t, x=300, y=400, button="left"):
    return [ev(seq, t, "mouse_down", x=x, y=y, button=button),
            ev(seq + 100, t + 0.1, "mouse_up", x=x, y=y, button=button)]


def key(seq, t, chars, keycode=0, flags=None):
    return ev(seq, t, "key_down", keycode=keycode, chars=chars, flags=flags or [])


class TestGrouping(unittest.TestCase):
    def test_click_pairs_down_up(self):
        actions = group_actions(click(1, 1.0))
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "click")
        self.assertEqual(actions[0]["event_refs"], [1, 101])

    def test_double_click_merges(self):
        actions = group_actions(click(1, 1.0) + click(3, 1.4))
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "double_click")
        self.assertEqual(len(actions[0]["event_refs"]), 4)

    def test_spaced_clicks_stay_separate(self):
        actions = group_actions(click(1, 1.0) + click(3, 3.0))
        self.assertEqual(len(actions), 2)
        self.assertTrue(all(a["action"] == "click" for a in actions))

    def test_type_burst_with_space_and_backspace(self):
        events = [key(1, 1.0, "h"), key(2, 1.1, "i"), key(3, 1.2, " "),
                  key(4, 1.3, "x"), key(5, 1.4, "", keycode=51), key(6, 1.5, "y")]
        actions = group_actions(events)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "type")
        self.assertEqual(actions[0]["input"]["text"], "hi y")

    def test_flags_events_do_not_split_type_burst_or_click(self):
        events = [
            ev(1, 1.0, "flags", keycode=56, flags=["shift"]),
            key(2, 1.05, "A", flags=["shift"]),
            ev(3, 1.15, "flags", keycode=56, flags=[]),
            key(4, 1.25, "0"),
            key(5, 1.35, "7"),
            ev(6, 2.0, "mouse_down", x=300, y=400, button="left"),
            ev(7, 2.05, "flags", keycode=56, flags=[]),
            ev(8, 2.1, "mouse_up", x=300, y=400, button="left"),
        ]
        actions = group_actions(events)
        self.assertEqual(len(actions), 2)
        self.assertEqual(actions[0]["action"], "type")
        self.assertEqual(actions[0]["input"]["text"], "A07")
        self.assertEqual(actions[1]["action"], "click")
        self.assertEqual(actions[1]["event_refs"], [6, 8])

    def test_type_burst_splits_on_gap(self):
        events = [key(1, 1.0, "a"), key(2, 5.0, "b")]
        actions = group_actions(events)
        self.assertEqual(len(actions), 2)

    def test_lone_backspace_is_keypress(self):
        actions = group_actions([key(1, 1.0, "", keycode=51)])
        self.assertEqual(actions[0]["action"], "keypress")
        self.assertEqual(actions[0]["input"]["key"], "backspace")

    def test_leading_backspaces_and_modifier_backspace_stay_keypresses(self):
        events = [
            key(1, 1.0, "", keycode=51),
            key(2, 1.15, "", keycode=51),
            key(3, 1.3, "A"),
            key(4, 1.4, "0"),
            key(5, 1.5, "7"),
        ]
        actions = group_actions(events)
        self.assertEqual([a["action"] for a in actions], ["keypress", "keypress", "type"])
        self.assertEqual(actions[0]["input"]["key"], "backspace")
        self.assertEqual(actions[1]["input"]["key"], "backspace")
        self.assertEqual(actions[2]["input"]["text"], "A07")

        mod_bs = group_actions([key(1, 1.0, "", keycode=51, flags=["opt"])])
        self.assertEqual(mod_bs[0]["action"], "keypress")
        self.assertEqual(mod_bs[0]["input"]["key"], "backspace")
        self.assertEqual(mod_bs[0]["input"]["flags"], ["opt"])

        only_bs = group_actions([key(1, 1.0, "", keycode=51), key(2, 1.1, "", keycode=51)])
        self.assertEqual([a["action"] for a in only_bs], ["keypress", "keypress"])

    def test_drag_survives_intervening_scroll(self):
        events = [
            ev(1, 1.0, "mouse_down", x=200, y=300, button="left"),
            ev(2, 1.2, "scroll", x=250, y=300, dx=0, dy=-1),
            ev(3, 1.5, "mouse_up", x=500, y=300, button="left"),
        ]
        actions = group_actions(events)
        self.assertEqual(actions[0]["action"], "drag")
        self.assertEqual(actions[0]["event_refs"], [1, 3])
        self.assertEqual(actions[0]["input"]["x2"], 500)

    def test_right_click_pairs_down_up(self):
        actions = group_actions(click(1, 1.0, button="right"))
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "click")
        self.assertEqual(actions[0]["input"]["button"], "right")
        self.assertEqual(actions[0]["event_refs"], [1, 101])

    def test_cmd_key_is_keypress_not_type(self):
        actions = group_actions([key(1, 1.0, "\x13", keycode=1, flags=["ctrl", "cmd"])])
        self.assertEqual(actions[0]["action"], "keypress")
        self.assertEqual(actions[0]["input"]["key"], "s")
        self.assertEqual(actions[0]["input"]["flags"], ["ctrl", "cmd"])

    def test_special_keys_named(self):
        actions = group_actions([key(1, 1.0, "\r", keycode=36)])
        self.assertEqual(actions[0]["input"]["key"], "return")

    def test_scroll_burst_aggregates(self):
        events = [ev(1, 1.0, "scroll", x=1, y=2, dx=0, dy=-3),
                  ev(2, 1.3, "scroll", x=1, y=2, dx=0, dy=-5)]
        actions = group_actions(events)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["input"]["dy"], -8)

    def test_events_sorted_regardless_of_input_order(self):
        events = [key(2, 2.0, "b"), key(1, 1.0, "a")]
        actions = group_actions(events)
        self.assertEqual(actions[0]["t_start"], 1.0)

    def test_drag_detected_when_release_moves_beyond_click_radius(self):
        events = [ev(1, 1.0, "mouse_down", x=200, y=300, button="left",
                     ax={"role": "AXSlider", "bbox": [190, 290, 20, 20]}),
                  ev(2, 1.8, "mouse_up", x=500, y=300, button="left")]
        actions = group_actions(events)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["action"], "drag")
        self.assertEqual(actions[0]["event_refs"], [1, 2])
        self.assertEqual(actions[0]["input"]["x2"], 500)
        self.assertEqual(actions[0]["input"]["ax"]["role"], "AXSlider")


class TestFramePairing(unittest.TestCase):
    def test_pre_post_pairing(self):
        frames = [frame(1, 0.5), frame(2, 1.5), frame(3, 2.5), frame(4, 3.5)]
        actions = [{"t_start": 1.6, "t_end": 1.7}]
        pair_frames(actions, frames, settle=0.4)
        self.assertEqual(actions[0]["pre_frame"], "frames/000002.jpg")
        self.assertEqual(actions[0]["post_frame"], "frames/000003.jpg")  # first >= 2.1

    def test_post_falls_back_to_frame_after_action_end(self):
        frames = [frame(1, 0.5), frame(2, 1.5), frame(3, 1.8)]
        actions = [{"t_start": 1.6, "t_end": 1.7}]
        pair_frames(actions, frames, settle=0.4)
        self.assertEqual(actions[0]["post_frame"], "frames/000003.jpg")

    def test_post_null_when_no_frame_after_action(self):
        frames = [frame(1, 0.5), frame(2, 1.5)]
        actions = [{"t_start": 1.6, "t_end": 1.7}]
        pair_frames(actions, frames, settle=0.4)
        self.assertIsNone(actions[0]["post_frame"])

    def test_no_frames_gives_nulls(self):
        actions = [{"t_start": 1.0, "t_end": 1.1}]
        pair_frames(actions, [])
        self.assertIsNone(actions[0]["pre_frame"])
        self.assertIsNone(actions[0]["post_frame"])

    def test_post_frame_caps_before_fast_next_action(self):
        frames = [frame(1, 0.5), frame(2, 1.25), frame(3, 1.6), frame(4, 2.5)]
        actions = [{"t_start": 1.0, "t_end": 1.1}, {"t_start": 1.3, "t_end": 1.4}]
        pair_frames(actions, frames, settle=0.4)
        # settle would pick frame 3 (1.6 > next action at 1.3); should pick frame 2 (1.25) instead
        self.assertEqual(actions[0]["post_frame"], "frames/000002.jpg")
        self.assertEqual(actions[1]["post_frame"], "frames/000004.jpg")


class TestFullPipeline(unittest.TestCase):
    def test_build_actions_end_to_end(self):
        rows = ([frame(1, 0.5), frame(2, 1.5), frame(3, 2.5)] +
                click(1, 1.0, x=600, y=600) +
                [key(5, 2.0, "a")])
        actions = build_actions(rows, WIN)
        self.assertEqual(len(actions), 2)
        self.assertEqual(actions[0]["step"], 1)
        # window at (100,200) size 1000x800 → rel (0.5, 0.5)
        self.assertEqual(actions[0]["input"]["x_rel"], 0.5)
        self.assertEqual(actions[0]["input"]["y_rel"], 0.5)
        self.assertTrue(actions[0]["input"]["windowed"])

    def test_outside_window_flagged(self):
        rows = [frame(1, 0.5)] + click(1, 1.0, x=5000, y=5000)
        actions = build_actions(rows, WIN)
        self.assertFalse(actions[0]["input"]["windowed"])

    def test_type_rows_have_no_coords(self):
        rows = [frame(1, 0.5), key(1, 1.0, "a")]
        actions = build_actions(rows, WIN)
        self.assertNotIn("x_rel", actions[0]["input"])

    def test_drag_and_ax_bbox_normalized(self):
        # WIN = (100, 200, 1000, 800)
        rows = [
            frame(1, 0.5), frame(2, 2.5),
            ev(1, 1.0, "mouse_down", x=200, y=400, button="left",
               ax={"role": "AXButton", "title": "Save", "bbox": [150, 360, 100, 80]}),
            ev(2, 1.4, "mouse_up", x=600, y=600, button="left"),
        ]
        actions = build_actions(rows, WIN)
        inp = actions[0]["input"]
        self.assertEqual(actions[0]["action"], "drag")
        self.assertEqual((inp["x_rel"], inp["y_rel"]), (0.1, 0.25))
        self.assertEqual((inp["x2_rel"], inp["y2_rel"]), (0.5, 0.5))
        self.assertEqual(inp["bbox_rel"], [0.05, 0.2, 0.15, 0.3])

    def test_ax_full_window_container_bbox_omitted(self):
        rows = [
            frame(1, 0.5),
            ev(1, 1.0, "mouse_down", x=300, y=400, button="left",
               ax={"role": "AXGroup", "bbox": [100, 200, 1000, 800]}),
            ev(2, 1.1, "mouse_up", x=300, y=400, button="left"),
        ]
        actions = build_actions(rows, WIN)
        self.assertNotIn("bbox_rel", actions[0]["input"])
        self.assertEqual(actions[0]["input"]["ax"]["role"], "AXGroup")


if __name__ == "__main__":
    unittest.main()
