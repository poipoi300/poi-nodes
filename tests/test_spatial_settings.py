"""Contract and security tests for PoiSpatialSettings, PoiSpatialChannel, and spatial_vram.

Run from the repository root with:
  python3 -m unittest tests.test_spatial_settings
"""

from __future__ import annotations

import datetime as dt
import importlib
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_poi_spatial_settings_tests"
spec = importlib.util.spec_from_file_location(PACKAGE, ROOT / "py" / "__init__.py")
assert spec is not None and spec.loader is not None
package = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE] = package
spec.loader.exec_module(package)

spatial_vram = importlib.import_module(f"{PACKAGE}.spatial_vram")
spatial_settings = importlib.import_module(f"{PACKAGE}.spatial_settings")


class SpatialVramTests(unittest.TestCase):
    def test_explicit_overrides_and_bool_rejection(self) -> None:
        est = spatial_vram.estimate_workflow_resources(
            {},
            ckpt_vram_mib=7000,
            workflow_peak_vram_mib=9500,
            ram_mib=12000,
            gpu_exclusive=True,
        )
        self.assertEqual(est.ckpt_vram_mib, 7000)
        self.assertEqual(est.workflow_peak_vram_mib, 9500)
        self.assertEqual(est.ram_mib, 12000)
        self.assertTrue(est.gpu_exclusive)
        self.assertEqual(est.source, "explicit")

        with self.assertRaises(ValueError):
            spatial_vram.estimate_workflow_resources({}, ckpt_vram_mib=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            spatial_vram.estimate_workflow_resources({}, workflow_peak_vram_mib=-1)
        with self.assertRaises(ValueError):
            spatial_vram.estimate_workflow_resources({}, workflow_peak_vram_mib=999_999)
        with self.assertRaises(ValueError):
            spatial_vram.estimate_workflow_resources({}, gpu_exclusive="yes")  # type: ignore[arg-type]

    def test_family_classification_distinguishes_kontext_flux_and_t5xxl(self) -> None:
        self.assertEqual(spatial_vram.classify_model_family(["flux1-kontext-dev-fp8.safetensors"])[0], "Kontext")
        self.assertEqual(spatial_vram.classify_model_family(["flux1-dev-fp8.safetensors"])[0], "Flux")
        self.assertEqual(spatial_vram.classify_model_family(["flux1-dev-e4m3fn.safetensors"])[1], 11500)
        self.assertEqual(spatial_vram.classify_model_family(["flux1-dev-fp8scaled.safetensors"])[1], 11500)
        self.assertEqual(spatial_vram.classify_model_family(["anima_v2.safetensors"])[0], "Anima")
        # t5xxl / umt5_xxl must not collide with SDXL's "xl" regex.
        self.assertEqual(spatial_vram.classify_model_family(["t5xxl_fp8_e4m3fn.safetensors"])[0], "Unknown")
        self.assertEqual(spatial_vram.classify_model_family(["umt5_xxl_fp8_e4m3fn_scaled.safetensors"])[0], "Unknown")
        for sdxl_name in (
            "ponyDiffusionV6XL.safetensors",
            "juggernautXL_v9.safetensors",
            "juggernautXL_v1.5.safetensors",
            "sdxlTurbo.safetensors",
            "waiNSFWIllustrious_v140.safetensors",
            "animagineXL31.safetensors",
            "realvisxlV50.safetensors",
        ):
            with self.subTest(sdxl_name=sdxl_name):
                self.assertEqual(spatial_vram.classify_model_family([sdxl_name])[0], "SDXL")
        self.assertEqual(spatial_vram.classify_model_family(["v1-5-pruned.safetensors"])[0], "SD1")

        # Already-FP8 file named e4m3fn must not get halved by _dtype_factor.
        self.assertGreater(
            spatial_vram._dtype_factor("flux1-dev-e4m3fn.safetensors", "fp8_e4m3fn"),
            1.0,
        )

    def test_comfy_model_resolver_containment_and_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models" / "checkpoints"
            root.mkdir(parents=True)
            valid = root / "ok.safetensors"
            valid.write_bytes(b"\0" * 1024)
            outside = Path(tmp) / "tiny.txt"
            outside.write_bytes(b"\0" * 16)

            class FakeFolderPaths:
                def get_folder_paths(self, key: str) -> list[str]:
                    return [str(root)] if key == "checkpoints" else []

                def get_full_path(self, _key: str, name: str) -> str | None:
                    if name == "escape_via_impl.safetensors":
                        return str(outside)
                    if name == "perm_err.safetensors":
                        return str(root / "no_perm" / "a.safetensors")
                    return str(root / name)

            resolver = spatial_vram.default_comfy_model_resolver(FakeFolderPaths())
            assert resolver is not None
            self.assertEqual(resolver("checkpoints", "ok.safetensors"), str(valid))
            # Rejects traversal, absolute paths, drive paths, and out-of-root returns.
            self.assertIsNone(resolver("checkpoints", "../tiny.txt"))
            self.assertIsNone(resolver("checkpoints", str(outside)))
            self.assertIsNone(resolver("checkpoints", "C:\\Windows\\win.ini"))
            self.assertIsNone(resolver("checkpoints", "escape_via_impl.safetensors"))

            # Unreadable directory does not raise PermissionError out of resolver.
            no_perm_dir = root / "no_perm"
            no_perm_dir.mkdir()
            (no_perm_dir / "a.safetensors").write_bytes(b"\0" * 16)
            no_perm_dir.chmod(0o000)
            try:
                self.assertIsNone(resolver("checkpoints", "perm_err.safetensors"))
            finally:
                no_perm_dir.chmod(0o700)

    def test_vram_overflow_negative_upscale_order_and_none_lora(self) -> None:
        # Huge ints must not raise OverflowError; negative upscale must not inflate VRAM.
        prompt_bad_upscale = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_base.safetensors"}},
            "2": {"class_type": "LatentUpscaleBy", "inputs": {"scale_by": 10**400}},
            "3": {"class_type": "LatentUpscale", "inputs": {"width": -4096, "height": -4096}},
            "4": {"class_type": "LatentUpscale", "inputs": {"width": 10**200, "height": 10**200}},
            "5": {
                "class_type": "Power Lora Loader (rgthree)",
                "inputs": {"lora_1": {"on": True, "lora": "None", "strength": 1.0}},
            },
        }
        est_neg_only = spatial_vram.estimate_workflow_resources(
            {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_base.safetensors"}},
                "2": {"class_type": "LatentUpscaleBy", "inputs": {"scale_by": 10**400}},
                "3": {"class_type": "LatentUpscale", "inputs": {"width": -4096, "height": -4096}},
                "5": {
                    "class_type": "Power Lora Loader (rgthree)",
                    "inputs": {"lora_1": {"on": True, "lora": "None", "strength": 1.0}},
                },
            }
        )
        baseline = spatial_vram.estimate_workflow_resources(
            {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_base.safetensors"}}}
        )
        self.assertEqual(est_neg_only.workflow_peak_vram_mib, baseline.workflow_peak_vram_mib)
        self.assertEqual(est_neg_only.ckpt_vram_mib, baseline.ckpt_vram_mib)

        # Clamped huge positive upscale does not overflow float().
        est_huge = spatial_vram.estimate_workflow_resources(prompt_bad_upscale)
        self.assertGreater(est_huge.workflow_peak_vram_mib, baseline.workflow_peak_vram_mib)

        # LatentUpscale before EmptyLatentImage computes ratio against final latent size.
        est_before = spatial_vram.estimate_workflow_resources(
            {
                "1": {"class_type": "LatentUpscale", "inputs": {"width": 1024, "height": 1024}},
                "2": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
            }
        )
        est_after = spatial_vram.estimate_workflow_resources(
            {
                "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
                "2": {"class_type": "LatentUpscale", "inputs": {"width": 1024, "height": 1024}},
            }
        )
        self.assertEqual(est_before.workflow_peak_vram_mib, est_after.workflow_peak_vram_mib)

    def test_file_stat_and_real_comfy_nodes_including_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unet_file = Path(tmp) / "anima_dit.gguf"
            unet_file.write_bytes(b"\0" * (4 * 1024 * 1024))  # 4 MiB fake file
            lora_file = Path(tmp) / "style.safetensors"
            lora_file.write_bytes(b"\0" * (2 * 1024 * 1024))  # 2 MiB

            prompt = {
                "1": {
                    "class_type": "GGUFLoader",
                    "inputs": {"unet_name": "anima_dit.gguf"},
                },
                "2": {
                    "class_type": "Power Lora Loader (rgthree)",
                    "inputs": {
                        "lora_1": {"on": True, "lora": "style.safetensors", "strength": 0.8},
                        "lora_2": {"on": False, "lora": "disabled.safetensors", "strength": 1.0},
                    },
                },
                "3": {
                    "class_type": "AnimaLLLiteApply_sdscripts",
                    "inputs": {"lllite_name": "edge_lllite.safetensors"},
                },
                "4": {
                    "class_type": "EmptyLatentImage",
                    # Linked inputs must not crash estimator!
                    "inputs": {"width": ["99", 0], "height": ["99", 1], "batch_size": 2},
                },
                "5": {
                    "class_type": "SDXLAspectRatio",
                    "inputs": {"aspect_ratio": "1344x768 (16:9)", "batch_size": 2},
                },
            }

            def resolver(folder: str, name: str) -> str | None:
                if folder == "unet" and name == "anima_dit.gguf":
                    return str(unet_file)
                if folder == "loras" and name == "style.safetensors":
                    return str(lora_file)
                return None

            est = spatial_vram.estimate_workflow_resources(prompt, model_path_resolver=resolver)
            self.assertEqual(est.source, "file_stat")
            self.assertEqual(est.model_family, "Anima")
            self.assertGreaterEqual(est.ckpt_vram_mib, 64)
            self.assertGreater(est.workflow_peak_vram_mib, est.ckpt_vram_mib)

            floor = spatial_vram.heuristic_vram_floor(prompt)
            self.assertGreaterEqual(floor, 4096)


class SpatialSettingsNodeTests(unittest.TestCase):
    def test_node_metadata_and_is_changed(self) -> None:
        cls = spatial_settings.PoiSpatialSettings
        self.assertTrue(cls.OUTPUT_NODE)
        self.assertTrue(cls.NOT_IDEMPOTENT)
        self.assertEqual(cls.CATEGORY, "poi/spatial")
        self.assertTrue(math.isnan(cls.IS_CHANGED(output_base_folder="x")))
        self.assertEqual(cls.RETURN_TYPES, ("STRING", "STRING"))
        self.assertEqual(cls.RETURN_NAMES, ("filename_prefix", "settings_json"))

    def test_apply_handles_none_and_dict_extra_pnginfo_and_channels_chaining(self) -> None:
        ch_node = spatial_settings.PoiSpatialChannel()
        ch1, _ = ch_node.emit("spatial.bindings", '{"positive_node_id": "6"}', True)
        ch2, _ = ch_node.emit("plugin.alpha", '{"mode": "fast"}', True, channels_in=ch1)
        ch3, _ = ch_node.emit("plugin.disabled", '{"x": 1}', False, channels_in=ch2)
        self.assertNotIn("plugin.disabled", ch3)
        self.assertEqual(set(ch3.keys()), {"spatial.bindings", "plugin.alpha"})

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "comfy_out"
            live_dir = out_dir / "spatial_live"
            live_dir.mkdir(parents=True)

            node = spatial_settings.PoiSpatialSettings(
                output_dir_resolver=lambda: str(out_dir),
                now_provider=lambda: dt.datetime(2026, 12, 12, 17, 30, 0),
            )
            prompt = {
                "1": {
                    "class_type": "CheckpointLoaderSimple",
                    "inputs": {"ckpt_name": "illustriousXL_v1.safetensors"},
                }
            }

            # None extra_pnginfo must not raise TypeError.
            res_none = node.apply(
                output_base_folder=str(live_dir),
                output_subfolder="runs/%date:yyyy-MM-dd%",
                filename_prefix="gen",
                ckpt_vram_mib=0,
                workflow_peak_vram_mib=0,
                ram_mib=0,
                gpu_exclusive=False,
                channels_json='{"spatial.bindings": {"sampler_node_id": "3"}}',
                channels_in=ch3,
                prompt=prompt,
                extra_pnginfo=None,
                unique_id="42",
            )
            prefix, payload_str = res_none["result"]
            self.assertEqual(prefix, "spatial_live/runs/2026-12-12/gen")
            payload = json.loads(payload_str)
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["node_id"], "42")
            self.assertFalse(payload["output"]["outside_comfy_root"])
            self.assertEqual(
                payload["channels"]["spatial.bindings"],
                {"positive_node_id": "6", "sampler_node_id": "3"},
            )
            self.assertEqual(payload["channels"]["plugin.alpha"], {"mode": "fast"})

            # Dict extra_pnginfo gets mutated in place.
            extra: dict[str, object] = {}
            node.apply(
                output_base_folder=str(live_dir),
                output_subfolder="",
                filename_prefix="gen",
                ckpt_vram_mib=6400,
                workflow_peak_vram_mib=9600,
                ram_mib=8192,
                gpu_exclusive=False,
                channels_json="{}",
                prompt=prompt,
                extra_pnginfo=extra,
                unique_id="42",
            )
            self.assertIn("spatial_settings", extra)

    def test_outside_comfy_root_and_symlink_containment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real_out = Path(tmp) / "real_out"
            inside = real_out / "live"
            inside.mkdir(parents=True)
            linked_out = Path(tmp) / "linked_out"
            linked_out.symlink_to(real_out, target_is_directory=True)
            outside = Path(tmp) / "elsewhere"
            outside.mkdir()

            # Contained via symlink/junction.
            res_in = spatial_settings.resolve_output_paths(
                output_base_folder=str(linked_out / "live"),
                output_subfolder="sub",
                filename_prefix="item",
                comfy_output_dir=str(real_out),
            )
            self.assertFalse(res_in.outside_comfy_root)
            self.assertEqual(res_in.save_image_prefix, "live/sub/item")

            # Outside root flagged cleanly.
            res_out = spatial_settings.resolve_output_paths(
                output_base_folder=str(outside),
                output_subfolder="sub",
                filename_prefix="item",
                comfy_output_dir=str(real_out),
            )
            self.assertTrue(res_out.outside_comfy_root)
            self.assertEqual(res_out.save_image_prefix, "sub/item")

            # Relative comfy_output_dir must not double prefix, and None must preserve relative base.
            res_rel_comfy = spatial_settings.resolve_output_paths(
                output_base_folder="live",
                output_subfolder="sub",
                filename_prefix="gen",
                comfy_output_dir="output",
            )
            self.assertFalse(res_rel_comfy.outside_comfy_root)
            self.assertEqual(res_rel_comfy.save_image_prefix, "live/sub/gen")

            res_no_comfy = spatial_settings.resolve_output_paths(
                output_base_folder="live",
                output_subfolder="sub",
                filename_prefix="gen",
                comfy_output_dir=None,
            )
            self.assertFalse(res_no_comfy.outside_comfy_root)
            self.assertEqual(res_no_comfy.save_image_prefix, "live/sub/gen")

            # Cross-OS Windows drive path on POSIX must never resolve relative to CWD.
            res_cross_os = spatial_settings.resolve_output_paths(
                output_base_folder="C:/Windows/System32",
                output_subfolder="sub",
                filename_prefix="gen",
                comfy_output_dir=str(Path.cwd()),
            )
            self.assertTrue(res_cross_os.outside_comfy_root)
            self.assertEqual(res_cross_os.save_image_prefix, "sub/gen")

            # Relative base with foreign-OS absolute comfy_output_dir preserves rel_base cleanly.
            res_foreign_comfy = spatial_settings.resolve_output_paths(
                output_base_folder="live",
                output_subfolder="sub",
                filename_prefix="gen",
                comfy_output_dir="C:\\ComfyUI\\output",
            )
            self.assertFalse(res_foreign_comfy.outside_comfy_root)
            self.assertEqual(res_foreign_comfy.save_image_prefix, "live/sub/gen")
            self.assertEqual(res_foreign_comfy.resolved_base_folder, "C:\\ComfyUI\\output\\live")

    def test_path_and_date_macro_security_rejections(self) -> None:
        bad_subpaths = [
            "%date:..%/pwn",
            ".%date:.%/pwn",
            "%date:C:\\evil%",
            "%date:yyyy/MM%",
            "%DATE:..%/pwn",
            "../escape",
            "ok/../../escape",
            "/abs/path",
            "\\\\server\\share",
            "sub\\back",
            "CON",
            "CON .txt",
            "sub/NUL.txt",
            "bad:colon",
            "trailing.",
            "bidi\u202eoverride",
            "alm\u061cmark",
            "c1\u009bcsi",
            "ctrl\x00byte",
        ]
        for bad in bad_subpaths:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                spatial_settings.validate_subpath(bad, field="output_subfolder")
        for bad_prefix in ("\x1cgen", "\u0085gen", "\x1c", "\ngen\r"):
            with self.subTest(bad_prefix=bad_prefix), self.assertRaises(ValueError):
                spatial_settings.validate_filename_prefix(bad_prefix)

        for bad_base in [
            "\\\\attacker\\share",
            "//attacker/share",
            "\\Windows\\System32",
            "\\??\\C:\\Windows",
            "C:relative",
            "\u00e9:/foo",
            "\x1csub",
            "\u0085sub",
            "/a/../b",
            "%date:yyyy%",
            "%DATE:..%",
            "CON",
            "CON .txt",
            "sub/NUL.txt",
            "bad:colon",
            "trailing.",
            "a*b?c",
            "/safe/CON/sub",
            "C:/safe/NUL.txt",
        ]:
            with self.subTest(bad_base=bad_base), self.assertRaises(ValueError):
                spatial_settings.validate_base_folder(bad_base)

    def test_channel_security_rejections(self) -> None:
        for bad_ns in ["", " plugin.a ", "UpperCase", "../evil", "has space", "a" * 65, "-lead-dash"]:
            with self.subTest(bad_ns=bad_ns), self.assertRaises(ValueError):
                spatial_settings.validate_channel_namespace(bad_ns)

        with self.assertRaises(ValueError):
            spatial_settings.parse_channels_json('{" plugin.a ": {"x": 1}, "plugin.a": {"y": 2}}')
        with self.assertRaises(ValueError):
            spatial_settings.parse_channels_json('{"ok": {"x": NaN}}')
        with self.assertRaises(ValueError):
            spatial_settings.parse_channels_json('{"ok": {"x": Infinity}}')
        # Properly exercises MAX_JSON_DEPTH with an object payload containing deeply nested arrays.
        with self.assertRaises(ValueError):
            spatial_settings.parse_channels_json('{"ok": {"nested": ' + ("[" * 8) + "1" + ("]" * 8) + "}}")
        with self.assertRaises(ValueError):
            spatial_settings.parse_channels_json('{"ok": {"blob": "' + ("a" * 20_000) + '"}}')
        with self.assertRaises(ValueError):
            spatial_settings.parse_channels_json('{"ok": {"c1": "bad\u009b"}}')
        with self.assertRaises(ValueError):
            spatial_settings.parse_channels_json('{"ok": {"bad\\nkey": "val"}}')
        # Multiline whitespace (\t, \n, \r) is allowed inside channel string values.
        parsed_multiline = spatial_settings.parse_channels_json('{"ok": {"note": "line1\\n\\tline2\\r\\n"}}')
        self.assertEqual(parsed_multiline, {"ok": {"note": "line1\n\tline2\r\n"}})

    def test_extract_from_prompt_workflow_and_untrusted_extra(self) -> None:
        prompt = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_base.safetensors"}},
            "10": {
                "class_type": "PoiSpatialChannel",
                "inputs": {
                    "namespace": "plugin.a",
                    "payload_json": '{"k": 1}',
                    "enabled": True,
                },
            },
            "11": {
                "class_type": "PoiSpatialSettings",
                "inputs": {
                    "output_base_folder": "/data/live",
                    "output_subfolder": "sub",
                    "filename_prefix": "live",
                    "ckpt_vram_mib": 0,
                    "workflow_peak_vram_mib": 0,
                    "ram_mib": 0,
                    "gpu_exclusive": False,
                    "channels_json": '{"plugin.b": {"v": 2}}',
                    "channels_in": ["10", 0],
                },
            },
        }
        forged_extra = {
            "spatial_settings": {
                "schema_version": 1,
                "output": {"comfy_output_dir": "/etc"},
                "resources": {
                    "ckpt_vram_mib": 1,
                    "workflow_peak_vram_mib": 1,
                    "ram_mib": 1,
                    "gpu_exclusive": False,
                    "source": "file_stat",
                },
            }
        }
        untrusted = spatial_settings.extract_spatial_settings(
            prompt, extra_pnginfo=forged_extra, trust_extra_resources=False
        )
        assert untrusted is not None
        self.assertIsNone(untrusted["output"]["comfy_output_dir"])
        self.assertGreaterEqual(untrusted["resources"]["workflow_peak_vram_mib"], 6800)
        self.assertEqual(untrusted["channels"], {"plugin.a": {"k": 1}, "plugin.b": {"v": 2}})

        # UI workflow.nodes fallback decoding using frozen SETTINGS_INPUT_FIELD_NAMES.
        workflow = {
            "nodes": [
                {
                    "id": 20,
                    "type": "PoiSpatialChannel",
                    "widgets_values": ["plugin.ui", '{"hello": "world"}', True],
                },
                {
                    "id": 21,
                    "type": "PoiSpatialSettings",
                    "widgets_values": [
                        "/data/ui_live",
                        "batch",
                        "ui_gen",
                        0,
                        0,
                        0,
                        True,
                        '{"plugin.inline": {"n": 3}}',
                    ],
                },
            ]
        }
        from_ui = spatial_settings.extract_spatial_settings(None, workflow=workflow)
        assert from_ui is not None
        self.assertEqual(from_ui["output"]["base_folder"], "/data/ui_live")
        self.assertTrue(from_ui["resources"]["gpu_exclusive"])
        self.assertEqual(
            from_ui["channels"],
            {"plugin.ui": {"hello": "world"}, "plugin.inline": {"n": 3}},
        )

    def test_extract_hardening_deep_chain_cycle_extra_dos_links_and_trust(self) -> None:
        # 1) Deep 1200-node channel chain and unicode superscript key must not crash.
        deep_prompt: dict[str, object] = {
            "\u00b2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_base.safetensors"}},
        }
        for i in range(1200):
            node_inputs: dict[str, object] = {
                "namespace": "plugin.chain",
                "payload_json": f'{{"step": {i}}}',
                "enabled": False,
            }
            if i > 0:
                node_inputs["channels_in"] = [f"c{i - 1}", 0]
            deep_prompt[f"c{i}"] = {"class_type": "PoiSpatialChannel", "inputs": node_inputs}
        deep_prompt["settings"] = {
            "class_type": "PoiSpatialSettings",
            "inputs": {
                "output_base_folder": ["5", 0],  # linked input ignored safely
                "output_subfolder": None,
                "filename_prefix": ["6", 0],
                "ckpt_vram_mib": ["7", 0],
                "workflow_peak_vram_mib": None,
                "ram_mib": 16000,
                "gpu_exclusive": ["8", 0],
                "channels_json": None,
                "channels_in": ["c1199", 0],
            },
        }
        # Deeply nested extra_pnginfo string must not RecursionError when untrusted.
        dos_extra = {"spatial_settings": ("[" * 10000) + ("]" * 10000)}
        res = spatial_settings.extract_spatial_settings(
            deep_prompt, extra_pnginfo=dos_extra, trust_extra_resources=False
        )
        assert res is not None
        self.assertEqual(res["output"]["base_folder"], "")
        self.assertEqual(res["output"]["filename_prefix"], "spatial_live")
        self.assertEqual(res["resources"]["ram_mib"], 16000)

        # 2) Cyclic channel chain terminates cleanly.
        cyclic_prompt = {
            "1": {
                "class_type": "PoiSpatialChannel",
                "inputs": {
                    "namespace": "plugin.a",
                    "payload_json": '{"x": 1}',
                    "enabled": True,
                    "channels_in": ["2", 0],
                },
            },
            "2": {
                "class_type": "PoiSpatialChannel",
                "inputs": {
                    "namespace": "plugin.b",
                    "payload_json": '{"y": 2}',
                    "enabled": True,
                    "channels_in": ["1", 0],
                },
            },
            "3": {
                "class_type": "PoiSpatialSettings",
                "inputs": {
                    "output_base_folder": "",
                    "output_subfolder": "",
                    "filename_prefix": "gen",
                    "ckpt_vram_mib": 0,
                    "workflow_peak_vram_mib": 0,
                    "ram_mib": 0,
                    "gpu_exclusive": False,
                    "channels_json": "{}",
                    "channels_in": ["1", 0],
                },
            },
        }
        cyc = spatial_settings.extract_spatial_settings(cyclic_prompt)
        assert cyc is not None
        self.assertEqual(cyc["channels"], {"plugin.a": {"x": 1}, "plugin.b": {"y": 2}})

        # 3) Untrusted extra-only cannot forge gpu_exclusive=True; schema mismatch ignored.
        forged_exclusive = spatial_settings.extract_spatial_settings(
            None,
            extra_pnginfo={
                "spatial_settings": {
                    "schema_version": 1,
                    "output": {},
                    "resources": {"gpu_exclusive": True},
                }
            },
            trust_extra_resources=False,
        )
        assert forged_exclusive is not None
        self.assertFalse(forged_exclusive["resources"]["gpu_exclusive"])

        for bad_sv in (99, None, 1.0, True):
            with self.subTest(bad_sv=bad_sv):
                self.assertIsNone(
                    spatial_settings.extract_spatial_settings(
                        None,
                        extra_pnginfo={"spatial_settings": {"schema_version": bad_sv, "output": {}}},
                        trust_extra_resources=False,
                    )
                )

        # apply() validates unique_id via _validate_node_id so it cannot emit unextractable metadata.
        node = spatial_settings.PoiSpatialSettings(output_dir_resolver=lambda: None)
        with self.assertRaises(ValueError):
            node.apply(
                output_base_folder="",
                output_subfolder="",
                filename_prefix="gen",
                ckpt_vram_mib=0,
                workflow_peak_vram_mib=0,
                ram_mib=0,
                gpu_exclusive=False,
                unique_id="bad\u202eid",
            )

        # 4) trust_extra_resources=True preserves source="file_stat" and explicit prompt ram_mib.
        trusted = spatial_settings.extract_spatial_settings(
            {
                "1": {
                    "class_type": "PoiSpatialSettings",
                    "inputs": {
                        "output_base_folder": "",
                        "output_subfolder": "",
                        "filename_prefix": "gen",
                        "ckpt_vram_mib": 0,
                        "workflow_peak_vram_mib": 0,
                        "ram_mib": 16000,
                        "gpu_exclusive": False,
                        "channels_json": "{}",
                    },
                }
            },
            extra_pnginfo={
                "spatial_settings": {
                    "schema_version": 1,
                    "output": {},
                    "resources": {
                        "ckpt_vram_mib": 6848,
                        "workflow_peak_vram_mib": 8960,
                        "ram_mib": 8560,
                        "gpu_exclusive": False,
                        "source": "file_stat",
                    },
                }
            },
            trust_extra_resources=True,
        )
        assert trusted is not None
        self.assertEqual(trusted["resources"]["source"], "file_stat")
        self.assertEqual(trusted["resources"]["ckpt_vram_mib"], 6848)
        self.assertEqual(trusted["resources"]["ram_mib"], 16000)

        # trust_extra_resources=True with ckpt_vram=0 and explicit peak_vram (> and < stat_ckpt)
        for peak_override, expected_peak in ((10240, 10240), (2048, 6848)):
            with self.subTest(peak_override=peak_override):
                t_peak = spatial_settings.extract_spatial_settings(
                    {
                        "1": {
                            "class_type": "PoiSpatialSettings",
                            "inputs": {
                                "output_base_folder": "",
                                "output_subfolder": "",
                                "filename_prefix": "gen",
                                "ckpt_vram_mib": 0,
                                "workflow_peak_vram_mib": peak_override,
                                "ram_mib": 0,
                                "gpu_exclusive": False,
                                "channels_json": "{}",
                            },
                        }
                    },
                    extra_pnginfo={
                        "spatial_settings": {
                            "schema_version": 1,
                            "output": {},
                            "resources": {
                                "ckpt_vram_mib": 6848,
                                "workflow_peak_vram_mib": 8960,
                                "ram_mib": 8560,
                                "gpu_exclusive": False,
                                "source": "file_stat",
                            },
                        }
                    },
                    trust_extra_resources=True,
                )
                assert t_peak is not None
                self.assertEqual(t_peak["resources"]["source"], "file_stat")
                self.assertEqual(t_peak["resources"]["ckpt_vram_mib"], 6848)
                self.assertEqual(t_peak["resources"]["workflow_peak_vram_mib"], expected_peak)

        # 5) Workflow links order overrides list order, and muted/bypassed nodes are skipped.
        wf_with_links = {
            "nodes": [
                # Downstream channel appears EARLIER in nodes list than upstream!
                {
                    "id": 10,
                    "type": "PoiSpatialChannel",
                    "mode": 0,
                    "inputs": [{"name": "channels_in", "link": 100}],
                    "widgets_values": ["plugin.shared", '{"v": "downstream"}', True],
                },
                {
                    "id": 20,
                    "type": "PoiSpatialChannel",
                    "mode": 0,
                    "inputs": [{"name": "channels_in", "link": None}],
                    "widgets_values": ["plugin.shared", '{"v": "upstream", "keep": 1}', True],
                },
                # Unwired channel must be ignored when links metadata is present.
                {
                    "id": 30,
                    "type": "PoiSpatialChannel",
                    "mode": 0,
                    "inputs": [],
                    "widgets_values": ["plugin.unwired", '{"x": 1}', True],
                },
                # Muted (mode=2) and bypassed (mode=4) settings nodes must be skipped; unhashable ids ignored.
                {
                    "id": ["unhashable"],
                    "type": "PoiSpatialSettings",
                    "mode": 0,
                    "inputs": [],
                    "widgets_values": ["/bad_id", "", "bad", 0, 0, 0, False, "{}"],
                },
                {
                    "id": 40,
                    "type": "PoiSpatialSettings",
                    "mode": 2,
                    "inputs": [],
                    "widgets_values": ["/muted", "", "muted", 0, 0, 0, False, "{}"],
                },
                {
                    "id": 41,
                    "type": "PoiSpatialSettings",
                    "mode": 4,
                    "inputs": [],
                    "widgets_values": ["/bypassed", "", "bypassed", 0, 0, 0, False, "{}"],
                },
                {
                    "id": 50,
                    "type": "PoiSpatialSettings",
                    "mode": 0,
                    "inputs": [{"name": "channels_in", "link": 101}],
                    "widgets_values": ["/active", "", "active", 0, 0, 0, False, "{}"],
                },
            ],
            "links": [
                [["unhashable_link"], 20, 0, 10, 0, "POI_SPATIAL_CHANNELS"],
                [100, 20, 0, 10, 0, "POI_SPATIAL_CHANNELS"],
                [101, 10, 0, 50, 0, "POI_SPATIAL_CHANNELS"],
            ],
        }
        wf_res = spatial_settings.extract_spatial_settings(None, workflow=wf_with_links)
        assert wf_res is not None
        self.assertEqual(wf_res["node_id"], "50")
        self.assertEqual(wf_res["output"]["base_folder"], "/active")
        self.assertEqual(wf_res["channels"], {"plugin.shared": {"v": "downstream", "keep": 1}})

    def test_root_node_mappings_export_without_comfyui(self) -> None:
        # Verify __init__.py syntax & mapping names without importing ComfyUI runtime.
        init_src = (ROOT / "__init__.py").read_text(encoding="utf-8")
        self.assertIn('"PoiSpatialSettings": PoiSpatialSettings', init_src)
        self.assertIn('"PoiSpatialChannel": PoiSpatialChannel', init_src)


if __name__ == "__main__":
    unittest.main()
