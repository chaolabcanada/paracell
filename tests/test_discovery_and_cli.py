"""Tests for dataset auto-discovery, DirectoryFOV, and CLI inspect/init/run commands."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from typer.testing import CliRunner

from paracell.cli import app
from paracell.config import load_analysis_config
from paracell.discovery import (
    DirectoryFOV,
    EnvironmentInfo,
    build_preset_config,
    create_generic_plate,
    inspect_image_dir,
    save_analysis_config_yaml,
)
from paracell.pipeline import create_plate
from paracell.utils.metadata_repair import well_from_fov_prefix

runner = CliRunner()


def _write_gray_tif(path: Path, val: int = 42, shape=(16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full(shape, val, dtype=np.uint16)
    ok = cv2.imwrite(str(path), img)
    assert ok, f"Failed to write {path}"


def _write_multipage_tif(path: Path, vals=(10, 20, 30), shape=(16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pages = [np.full(shape, v, dtype=np.uint16) for v in vals]
    ok = cv2.imwritemulti(str(path), pages)
    assert ok, f"Failed to write multipage tif {path}"


def _fake_env(v3: bool = True, cuda: bool = True) -> EnvironmentInfo:
    return EnvironmentInfo(
        cpu_count=8,
        cuda_available=cuda,
        mps_available=False,
        gpu_names=["Mock GPU"] if cuda else [],
        extras={
            "v3": v3,
            "illumcor": False,
            "harmony": False,
            "questionary": True,
            "rich": True,
        },
        cellpose_major=4,
    )


class TestAutoDiscovery:
    def test_detects_chao_lab_layout(self, tmp_path: Path):
        plate_dir = tmp_path / "chao_plate"
        for well in ("A01", "A02"):
            for ch, v in (("DAPI", 10), ("CY5", 20), ("FITC", 30)):
                _write_gray_tif(plate_dir / f"{well}--W0001--P0001--3D Decon_{ch}.tif", v)

        ds = inspect_image_dir(plate_dir)
        assert ds.format == "chao_lab"
        assert ds.plate_type == "chao_lab"
        assert ds.n_wells == 2
        assert ds.n_fovs == 2
        assert set(ds.channels) == {"DAPI", "CY5", "FITC"}
        assert ds.suggested_seg_channels[1] == "DAPI"

    def test_detects_cell_painting_5ch_and_8ch(self, tmp_path: Path):
        p5 = tmp_path / "cp5"
        for well in ("A01", "B02"):
            for w in range(1, 6):
                _write_gray_tif(p5 / f"Plate1_{well}_s1_w{w}abcde.tif", w * 10)

        ds5 = inspect_image_dir(p5)
        assert ds5.format == "cell_painting"
        assert ds5.plate_type == "cell_painting"
        assert ds5.channels == ["DNA", "ER", "RNA", "AGP", "Mito"]
        assert ds5.raw_channel_tokens == ["w1", "w2", "w3", "w4", "w5"]
        assert ds5.suggested_seg_channels == ["AGP", "DNA"]
        assert not ds5.has_brightfield_triplet

        p8 = tmp_path / "cp8"
        for w in range(1, 9):
            _write_gray_tif(p8 / f"Plate2_C03_s1_w{w}ffff.tif", w * 10)

        ds8 = inspect_image_dir(p8)
        assert ds8.format == "cell_painting"
        assert ds8.channels == [
            "DNA",
            "ER",
            "RNA",
            "AGP",
            "Mito",
            "HighZBF",
            "Brightfield",
            "LowZBF",
        ]
        assert ds8.has_brightfield_triplet is True

    def test_detects_opera_phenix(self, tmp_path: Path):
        p = tmp_path / "phenix"
        for r, c in ((1, 1), (2, 12)):
            for ch in (1, 2, 3):
                _write_gray_tif(p / f"r{r:02d}c{c:02d}f01p01-ch{ch}sk1fk1fl1.tiff", ch * 50)

        ds = inspect_image_dir(p, channels=["DNA", "Actin", "Mito"])
        assert ds.format == "opera_phenix"
        assert ds.plate_type == "generic"
        assert ds.n_wells == 2
        assert ds.n_fovs == 2
        assert ds.channels == ["DNA", "Actin", "Mito"]

        plate = create_generic_plate(str(p), "phenix_test", detected=ds)
        assert [w.name for w in plate.wells] == ["A01", "B12"]
        fov = plate.wells[0].fovs[0]
        assert isinstance(fov, DirectoryFOV)
        fov.load_channels(suffixes=["DNA", "Mito"])
        assert set(fov.channels.keys()) == {"DNA", "Mito"}
        assert int(fov.channels["DNA"][0, 0]) == 50
        assert int(fov.channels["Mito"][0, 0]) == 150

    def test_detects_delimited_channels(self, tmp_path: Path):
        p = tmp_path / "delim"
        for well in ("A01", "A02"):
            for site in ("s1", "s2"):
                _write_gray_tif(p / f"{well}_{site}_DAPI.tif", 11)
                _write_gray_tif(p / f"{well}_{site}_GFP.tif", 22)
        # Ignored outputs and thumbnails should not break detection.
        _write_gray_tif(p / "A01_s1_thumb.tif", 99)
        (p / "A01_s1_seg.npz").write_bytes(b"fake")

        ds = inspect_image_dir(p)
        assert ds.format == "delimited_channels"
        assert ds.plate_type == "generic"
        assert ds.n_wells == 2
        assert ds.n_fovs == 4
        assert set(ds.channels) == {"DAPI", "GFP"}

    def test_detects_multipage_tiff_stack_and_loads_channels(self, tmp_path: Path):
        p = tmp_path / "stacks"
        _write_multipage_tif(p / "B03_fov1.tif", vals=(100, 200, 300))
        _write_multipage_tif(p / "B03_fov2.tif", vals=(110, 210, 310))

        ds = inspect_image_dir(p, channels=["DNA", "ER", "Actin"])
        assert ds.format == "multichannel_stack"
        assert ds.plate_type == "generic"
        assert ds.n_wells == 1
        assert ds.n_fovs == 2
        assert ds.channels == ["DNA", "ER", "Actin"]

        plate = create_generic_plate(str(p), "stack_plate", detected=ds)
        fov = plate.wells[0].fovs[0]
        fov.load_channels()
        assert int(fov.channels["DNA"][0, 0]) == 100
        assert int(fov.channels["ER"][0, 0]) == 200
        assert int(fov.channels["Actin"][0, 0]) == 300

    def test_detects_rgb_png_and_single_channel_flat(self, tmp_path: Path):
        rgb_dir = tmp_path / "rgb"
        rgb_dir.mkdir()
        bgr = np.zeros((16, 16, 3), dtype=np.uint8)
        bgr[:, :, 0] = 30  # B
        bgr[:, :, 1] = 20  # G
        bgr[:, :, 2] = 10  # R
        assert cv2.imwrite(str(rgb_dir / "A01_img1.png"), bgr)

        ds_rgb = inspect_image_dir(rgb_dir)
        assert ds_rgb.format == "multichannel_stack"
        assert ds_rgb.channels == ["R", "G", "B"]
        plate_rgb = create_generic_plate(str(rgb_dir), "rgb", detected=ds_rgb)
        fov_rgb = plate_rgb.wells[0].fovs[0]
        fov_rgb.load_channels()
        assert int(fov_rgb.channels["R"][0, 0]) == 10
        assert int(fov_rgb.channels["G"][0, 0]) == 20
        assert int(fov_rgb.channels["B"][0, 0]) == 30

        flat_dir = tmp_path / "flat"
        _write_gray_tif(flat_dir / "sample1.tif", 77)
        _write_gray_tif(flat_dir / "sample2.tif", 88)
        ds_flat = inspect_image_dir(flat_dir)
        assert ds_flat.format == "single_channel_flat"
        assert ds_flat.channels == ["Gray"]
        assert ds_flat.n_fovs == 2

    def test_create_plate_auto_and_resume_preserves_uuids(self, tmp_path: Path):
        img_dir = tmp_path / "delim_plate"
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        _write_gray_tif(img_dir / "A01_s1_DAPI.tif", 10)
        _write_gray_tif(img_dir / "A01_s1_GFP.tif", 20)

        p1 = create_plate("demo", str(img_dir), str(out_dir), "auto", overwrite_analysis=True)
        uuid1 = p1.wells[0].fovs[0]._uuid

        p2 = create_plate("demo", str(img_dir), str(out_dir), "generic", overwrite_analysis=False)
        uuid2 = p2.wells[0].fovs[0]._uuid
        assert uuid2 == uuid1

    def test_yaml_round_trip_all_presets(self, tmp_path: Path):
        p8 = tmp_path / "cp8"
        for w in range(1, 9):
            _write_gray_tif(p8 / f"Plate2_A01_s1_w{w}ffff.tif", w * 10)
        ds = inspect_image_dir(p8)
        env = _fake_env()

        for preset in ("classical", "v3", "fov", "virtual_cp"):
            cfg = build_preset_config(ds, tmp_path / f"out_{preset}", preset=preset, env=env)
            yaml_path = save_analysis_config_yaml(cfg, tmp_path / f"{preset}.yaml")
            loaded = load_analysis_config(str(yaml_path))
            assert loaded.plate_name == cfg.plate_name
            assert loaded.plate_type == cfg.plate_type
            assert loaded.embedding_mode == cfg.embedding_mode
            if preset == "virtual_cp":
                assert loaded.virtual_staining_config is not None
                assert loaded.virtual_staining_config.enabled is True
                assert (
                    loaded.virtual_staining_config.hf_repo_id == "nguyenldavid/paracell-virtual-cp"
                )

    def test_metadata_repair_well_from_fov_prefix_generic(self):
        assert well_from_fov_prefix("A01_s1", "generic") == "A01"
        assert well_from_fov_prefix("B12--W0001--P0001", "auto") == "B12"
        assert well_from_fov_prefix("unstructured_sample", "generic") == "W01"


class TestCLICommands:
    def test_cli_inspect_json_and_rich(self, tmp_path: Path):
        p = tmp_path / "plate"
        _write_gray_tif(p / "A01_s1_DAPI.tif", 10)
        _write_gray_tif(p / "A01_s1_GFP.tif", 20)

        res = runner.invoke(app, ["inspect", str(p), "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["format"] == "delimited_channels"
        assert data["n_wells"] == 1
        assert data["n_fovs"] == 1
        assert set(data["channels"]) == {"DAPI", "GFP"}

        res_rich = runner.invoke(app, ["inspect", str(p)])
        assert res_rich.exit_code == 0, res_rich.output
        assert "delimited_channels" in res_rich.output

    def test_cli_inspect_missing_dir_exits_1(self, tmp_path: Path):
        res = runner.invoke(app, ["inspect", str(tmp_path / "does_not_exist")])
        assert res.exit_code == 1

    def test_cli_init_yes_writes_loadable_yaml(self, tmp_path: Path):
        p = tmp_path / "plate"
        for w in range(1, 6):
            _write_gray_tif(p / f"Plate_A01_s1_w{w}abc.tif", w * 10)
        cfg_file = tmp_path / "custom_paracell.yaml"

        res = runner.invoke(
            app,
            ["init", str(p), "--preset", "fov", "--config-out", str(cfg_file), "--yes"],
        )
        assert res.exit_code == 0, res.output
        assert cfg_file.is_file()
        loaded = load_analysis_config(str(cfg_file))
        assert loaded.embedding_mode == "fov"
        assert loaded.plate_type == "cell_painting"
        assert loaded.channels == ["DNA", "ER", "RNA", "AGP", "Mito"]

    def test_cli_init_interactive_plain_prompts(self, tmp_path: Path):
        p = tmp_path / "plate"
        _write_gray_tif(p / "A01_s1_DAPI.tif", 10)
        _write_gray_tif(p / "A01_s1_Actin.tif", 20)
        cfg_file = tmp_path / "wizard.yaml"

        # Answers: plate_name, out_dir, channels, preset(1=classical), cfg_path, run_now(n)
        stdin_answers = (
            "\n".join(
                [
                    "my_plate",
                    str(tmp_path / "out_wiz"),
                    "Actin, DAPI",
                    "1",
                    str(cfg_file),
                    "n",
                ]
            )
            + "\n"
        )

        res = runner.invoke(app, ["init", str(p), "--plain"], input=stdin_answers)
        assert res.exit_code == 0, res.output
        assert cfg_file.is_file()
        loaded = load_analysis_config(str(cfg_file))
        assert loaded.plate_name == "my_plate"
        assert loaded.channels == ["Actin", "DAPI"]

    def test_cli_run_dry_run_and_mocked_execution(self, tmp_path: Path):
        p = tmp_path / "plate"
        _write_gray_tif(p / "A01_s1_DAPI.tif", 10)
        _write_gray_tif(p / "A01_s1_GFP.tif", 20)

        res_dry = runner.invoke(app, ["run", str(p), "--preset", "classical", "--dry-run"])
        assert res_dry.exit_code == 0, res_dry.output
        assert "Dry run complete" in res_dry.output
        assert not (p / "paracell_output").exists()

        out_dir = tmp_path / "run_out"
        with patch("paracell.pipeline.run_analysis") as mock_run:
            res_run = runner.invoke(
                app,
                [
                    "run",
                    str(p),
                    "--preset",
                    "fov",
                    "--backbone",
                    "DINOv3-ViT-L",
                    "--out",
                    str(out_dir),
                    "--yes",
                ],
            )
        assert res_run.exit_code == 0, res_run.output
        assert mock_run.call_count == 1
        called_cfg = mock_run.call_args[0][0]
        assert called_cfg.embedding_mode == "fov"
        assert called_cfg.analyses == ["DINOv3-ViT-L"]
        assert (out_dir / "paracell.yaml").is_file()
