import os
import sys
import cProfile
import joblib
from joblib import Parallel, delayed
from tqdm import tqdm
from datetime import datetime

import paradata
import manager
import segmentation
import improcess
import analysis
import paracell_io as pclio

def analyze_fov(well: paradata.Well, fov: paradata.FOV, segmentor, analyses, test_dir, channels, output_dir):
    tstart = datetime.now()
    fov.load_channels(
        parent_path=test_dir,
        divider="--3D Decon_",
        suffixes=channels
    )

    manager.FOVManager.construct_cells(
        fov=fov,
        segmentor=segmentor,
        parallel=False
    )

    for cell in fov.cells:
        cell: paradata.Cell
        for curr_analysis in analyses:
            curr_analysis.analyze_cell(cell, fov)
        cell.deallocate()
    
    tdelta = datetime.now() - tstart
    print(f"Completed analysis on {len(fov.cells)} cells in FOV {fov.prefix} (time elapsed: {tdelta}).")

    fov.to_csv(os.path.join(output_dir, f"{fov.prefix}_cells.csv"))
    fov.to_json(os.path.join(output_dir, f"{fov.prefix}_imdata.json"))

    fov.deallocate()

    return fov

def main():
    t_start = datetime.now()

    FROM_SCRATCH = False
    TEST_DIR = "/mnt/DQX/microscopy_data_raw/CDH1_Images/CDH1_KO5/Screen_001/processed"
    OUTPUT_DIR = "/mnt/FNX/paracell2_outputs/CDH1_KO5"
    CHANNELS = ["DAPI", "Cyan", "Cy3", "Cy5", "FITC"]
    PARALLEL = True
    SEG_MODE = "bulk"
    ANALYZE_FOVS = True
    START_WITH = 24

    # Create OUTPUT_DIR if not exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load plate, either from scratch (dir) or from specified JSON file

    if FROM_SCRATCH:
        plate = manager.PlateFactory.from_dir(
            "Testing", TEST_DIR, divider="--", pattern="*3D Decon*.tif"
        )
    else:
        plate = pclio.PlateDeserializer.from_json(os.path.join(OUTPUT_DIR, "plate.json"))
        
    plate.set_output_dir(OUTPUT_DIR)

    print(plate)
    print(plate.wells)
    print(f"\n\n{plate.get_well('Testing__Well__A1').fovs}")

    # deserialize plates from db/flatfile
    print("s")

    # load segmentor
    segmentor = segmentation.DefaultCellposeSegmentor(
        seg_chan1="Cyan",
        seg_chan2="DAPI",
        output_path=OUTPUT_DIR
    )

    analyses = [analysis.BasicImageFeatureAnalysis()]

    for i, well in enumerate(tqdm(plate.wells, desc="Wells")):
        well: paradata.Well
        if (i + 1) < START_WITH:
            print(f"Skipping well {well.name}...")
            continue

        all_fovs_segmented = True

        for fov in well.fovs:
            if os.path.isfile(segmentor.get_seg_path(fov)):
                print(f"Segmentation file found for {fov.prefix}. Skipping...")
                continue
            else:
                all_fovs_segmented = False
                break
        
        if not all_fovs_segmented:
            # Segment FOVs serially; skip if segmentation file exists
            if SEG_MODE == "bulk":
                segmentor.bulk_segment_fovs(well.name, well.fovs, parent_path=TEST_DIR)
            elif SEG_MODE == "serial":
                for fov in well.fovs:
                    if os.path.isfile(segmentor.get_seg_path(fov)):
                        print(f"Segmentation file found for {fov.prefix}. Skipping...")
                        continue
                    else:
                        fov.load_channels(
                            parent_path=TEST_DIR,
                            divider="--3D Decon_",
                            suffixes=CHANNELS
                        )
                        outlines = segmentor.get_seg_masks(fov)

        if ANALYZE_FOVS:
            # Analyze FOV in parallel
            if PARALLEL:
                fov_metadata_dicts = Parallel(n_jobs=16)(
                    delayed(analyze_fov)(well, fov, segmentor, analyses, TEST_DIR, CHANNELS, OUTPUT_DIR)
                    for fov in well.fovs
                )

                for fov_metadata_dict in fov_metadata_dicts:
                    well.add_fov_metadata(fov_metadata_dict)
            else:
                for fov in well.fovs:
                    analyze_fov(well, fov, segmentor, analyses, TEST_DIR, CHANNELS, OUTPUT_DIR)
    
    plate.to_json(os.path.join(OUTPUT_DIR, "plate.json"))

    t_end = datetime.now()
    print(f"Total time elapsed: {t_end - t_start}. Started at {t_start} and ended at {t_end}.")


if __name__ == "__main__":
    main()
    # cProfile.run("main()", sort="cumtime")
