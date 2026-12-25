"""End-to-end verification of P1 Studio v7.0.0 across all 6 internship tasks."""
from __future__ import annotations

from datetime import datetime
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "P1_App" / "7.0.0"
SAMPLES_DIR = ROOT / "P1_test_samples"
sys.path.insert(0, str(APP_DIR))
import studio
import tasks_ml


def check_live_server():
    markup = (APP_DIR / "portrait.html").read_text(encoding="utf-8")
    app = studio.Studio()
    if os.name == "nt":
        reason = studio.prepare_detector()
        app.engine.detector_reason = reason if reason != "ok" else "worker"
        app.engine.autoframe = reason == "ok"
    with studio.LocalServer(app, markup) as server:
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        app.thread.start()
        try:
            # Wait for baseline model worker ready
            for _ in range(360):
                req = urllib.request.Request(
                    server.origin + "/state",
                    headers={"Host": server.address, "X-P1": server.key},
                )
                st = json.loads(urllib.request.urlopen(req, timeout=5).read())
                if st["state"] == "ready":
                    break
                if st["state"] == "error":
                    raise RuntimeError(f"Baseline studio failed: {st}")
                time.sleep(0.5)
            assert st["state"] == "ready", f"Timed out waiting for baseline: {st}"
            print("[OK] Baseline studio ready:", st["version"], st["backend"], "auto:", st["auto"])

            # Verify all 6 HTML pages & /tasks/status
            for route in ("/", "/portrait.html", "/voice.html", "/sign.html", "/traffic.html", "/nationality.html"):
                resp = urllib.request.urlopen(server.origin + route, timeout=5)
                assert resp.status == 200, route
            tstat = json.loads(urllib.request.urlopen(urllib.request.Request(
                server.origin + "/tasks/status",
                headers={"Host": server.address, "X-P1": server.key},
            ), timeout=5).read())
            print("[OK] /tasks/status:", tstat)
            assert all(tstat[k] for k in ("task3_ready", "task4_ready", "task5_ready", "task6_ready"))

            # Task 1/2: Send one RGBA portrait buffer to /frame
            sample_t1 = SAMPLES_DIR / "utk_25_0_3.jpg"
            if not sample_t1.is_file():
                sample_t1 = sorted((ROOT / "UTKFace").glob("25_0_3_*.jpg"))[0]
            with Image.open(sample_t1) as im:
                rgb = im.convert("RGBA").resize((200, 200))
                rgba_bytes = rgb.tobytes()
            req = urllib.request.Request(
                server.origin + "/frame",
                data=rgba_bytes,
                method="POST",
                headers={
                    "Host": server.address,
                    "Origin": server.origin,
                    "X-P1": server.key,
                    "Content-Type": "application/octet-stream",
                    "X-Size": "200x200",
                    "X-Guide": "0.1,0.1,0.8",
                    "X-Seq": "1",
                    "X-Tab": "verify",
                },
            )
            f_res = json.loads(urllib.request.urlopen(req, timeout=15).read())
            print("[OK] Task 1/2 /frame:", f_res)
            assert f_res["state"] == "ok" and f_res["age"] >= 0

            def post_bin(path: str, payload: bytes, extra_headers: dict | None = None) -> dict:
                headers = {
                    "Host": server.address,
                    "Origin": server.origin,
                    "X-P1": server.key,
                    "Content-Type": "application/octet-stream",
                }
                if extra_headers:
                    headers.update(extra_headers)
                r = urllib.request.Request(
                    server.origin + path,
                    data=payload,
                    method="POST",
                    headers=headers,
                )
                return json.loads(urllib.request.urlopen(r, timeout=120).read())

            # Task 3: Test female rejection & male acceptance using real CREMA-D WAVs
            female_wav = (SAMPLES_DIR / "voice_female_1002.wav").read_bytes()
            male_wav = (SAMPLES_DIR / "voice_male_1001.wav").read_bytes()
            r_fem = post_bin("/voice/predict", female_wav)
            print("[OK] Task 3 female gate:", r_fem)
            assert r_fem["state"] == "rejected" and r_fem["message"] == "Upload male voice."

            r_male = post_bin("/voice/predict", male_wav)
            print("[OK] Task 3 male voice (age <= 60):", r_male)
            assert r_male["state"] == "ok" and r_male["gender"] == "Male"

            # Also check senior male actor 1034 (age 74)
            sen_wav = (SAMPLES_DIR / "voice_senior_male_1034.wav").read_bytes()
            r_sen = post_bin("/voice/predict", sen_wav)
            print("[OK] Task 3 senior male check (actor 1034, age 74):", r_sen)
            assert r_sen["state"] == "ok" and r_sen["gender"] == "Male"
            assert r_sen["senior_citizen"] is True and r_sen["age"] > 60.0 and r_sen["emotion"] is not None

            # Task 4: Test sign language frame + time-gate enforcement + evaluator bypass
            sign_jpg_bytes = (SAMPLES_DIR / "sign_friend.jpg").read_bytes()
            win = tasks_ml.TaskSuite.sign_window_status()
            r_sign = post_bin("/sign/predict", sign_jpg_bytes)
            print("[OK] Task 4 /sign/predict:", r_sign)
            if win["operational"]:
                assert r_sign["state"] == "ok" and r_sign["word"]
            else:
                assert r_sign["state"] == "closed"
            r_sign_bypass = post_bin("/sign/predict", sign_jpg_bytes, {"X-Bypass-Time": "1"})
            assert r_sign_bypass["state"] == "ok" and r_sign_bypass["word"]
            print("[OK] Task 4 /sign/predict (X-Bypass-Time=1):", r_sign_bypass)
            import unittest.mock as _mock
            _orig_win = tasks_ml.TaskSuite.sign_window_status
            with _mock.patch.object(
                tasks_ml.TaskSuite,
                "sign_window_status",
                staticmethod(lambda now=None: _orig_win(datetime(2026, 12, 22, 14, 0, 0))),
            ):
                r_closed = server.tasks.predict_sign(sign_jpg_bytes, bypass_window=False)
                r_demo = server.tasks.predict_sign(sign_jpg_bytes, bypass_window=True)
                assert r_closed["state"] == "closed" and not r_closed.get("bypass_active")
                assert r_demo["state"] == "ok" and r_demo["word"] and r_demo.get("bypass_active") is True
            closed_win = tasks_ml.TaskSuite.sign_window_status(datetime(2026, 12, 22, 14, 0, 0))
            open_win = tasks_ml.TaskSuite.sign_window_status(datetime(2026, 12, 22, 19, 30, 0))
            assert closed_win["operational"] is False and open_win["operational"] is True
            print("[OK] Task 4 time-window & closed-hour bypass checks passed")
            # HTML sanity checks for Task 2 (#group unchecked default) and Task 4 (#bypassBtn)
            idx_html = (APP_DIR / "index.html").read_text(encoding="utf-8")
            assert '<input id="group" type="checkbox" autocomplete="off">' in idx_html
            assert 'id="group" type="checkbox" checked' not in idx_html
            sgn_html = (APP_DIR / "sign.html").read_text(encoding="utf-8")
            assert 'id="bypassBtn"' in sgn_html and "X-Bypass-Time" in sgn_html
            print("[OK] Task 2 & Task 4 UI contract assertions passed")

            # Task 5: Test car colour & rectangle color rule on real blue + red car images
            r_blue = post_bin("/traffic/predict", (SAMPLES_DIR / "car_blue.jpg").read_bytes())
            assert r_blue["blue_car_count"] >= 1, "Expected >=1 detected blue car"
            assert all(car["rect_color"] == ("red" if car["is_blue"] else "blue") for car in r_blue["cars"])
            r_red = post_bin("/traffic/predict", (SAMPLES_DIR / "car_red.jpg").read_bytes())
            assert r_red["other_car_count"] >= 1
            assert all(car["rect_color"] == ("red" if car["is_blue"] else "blue") for car in r_red["cars"])
            print("[OK] Task 5 blue car (red box):", {k: r_blue[k] for k in ("car_count", "blue_car_count", "other_car_count", "people_count")})
            print("[OK] Task 5 red car (blue box):", {k: r_red[k] for k in ("car_count", "blue_car_count", "other_car_count", "people_count")})

            # Task 6: Test conditional outputs across UTKFace groups
            for race_id, expected_nat, expect_age, expect_dress in [
                (3, "Indian", True, True),
                (0, "United States", True, False),
                (1, "African", False, True),
                (2, "Other", False, False),
            ]:
                sample = SAMPLES_DIR / f"utk_28_0_{race_id}.jpg"
                if not sample.is_file():
                    sample = sorted((ROOT / "UTKFace").glob(f"28_0_{race_id}_*.jpg"))[0]
                r_nat = post_bin("/nationality/predict", sample.read_bytes())
                print(f"[OK] Task 6 sample race={race_id} ->", {k: r_nat[k] for k in ("nationality", "emotion", "age", "dress_color", "displayed_fields")})
                assert r_nat["state"] == "ok" and r_nat["emotion"]
                # Verify conditional contract matches predicted nationality
                pnat = r_nat["nationality"]
                if pnat == "Indian":
                    assert r_nat["age"] is not None and r_nat["dress_color"] is not None
                elif pnat == "United States":
                    assert r_nat["age"] is not None and r_nat["dress_color"] is None
                elif pnat == "African":
                    assert r_nat["age"] is None and r_nat["dress_color"] is not None
                else:
                    assert r_nat["age"] is None and r_nat["dress_color"] is None

            print("\nALL 6 TASKS VERIFIED END-TO-END AGAINST LIVE P1 STUDIO v7.0.0!")
        finally:
            server.shutdown()
            app.close()


if __name__ == "__main__":
    check_live_server()
