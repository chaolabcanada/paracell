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
from paracell.analyze import dfe, crop, vision
from paracell.improcess import illumination

def analyze_fov(well: paradata.Well, fov: paradata.FOV, segmentor, analyses, test_dir, channels, output_dir):
    tstart = datetime.now()
    fov.load_channels(
        parent_path=test_dir,
        divider="--3D Decon_",
        suffixes=channels
    )

    manager.FOVManager.construct_cells(
        fov=fov,
        segmentor=segmentor
    )

    for cell in fov.cells:
        cell: paradata.Cell
        # Load cell image
        cell.update_seg(cell._outline_idx)
        
        for curr_analysis in analyses:
            curr_analysis.analyze_cell(cell, fov)
        # cell.deallocate()
    
    tdelta = datetime.now() - tstart
    print(f"Completed analysis on {len(fov.cells)} cells in FOV {fov.prefix} (time elapsed: {tdelta}).")

    fov.to_csv(os.path.join(output_dir, f"{fov.prefix}_cells.csv"))
    fov.to_json(os.path.join(output_dir, f"{fov.prefix}_imdata.json"))

    fov.deallocate()

    return fov

def main():
    t_start = datetime.now()

    FROM_SCRATCH = True
    TEST_DIR = "/mnt/DQX/microscopy_data_raw/APC_Images/APC_KO1_Batch3_July_22_24/Screen_001/processed/"
    OUTPUT_DIR = "/mnt/FNX/paracell2_outputs/APC_latest/"
    CHANNELS = ["DAPI", "Cyan", "Cy3", "Cy5", "FITC"]
    PARALLEL = False
    SEG_MODE = "bulk" # bulk or serial
    ANALYZE_FOVS = True
    START_WITH = 0 # well 1 = A1
    MODEL_PATH = "/mnt/FNX/paracell2_outputs/Sandbox/models/14_07_2024-20-48-36_CDH1_KO5_3CHAN_95.pt"
    N_WORKERS = 12

    # illumination correction integration
    ILLUMCOR = True
    ILLUMCOR_MODEL_PATH = os.path.join(TEST_DIR, "illumcor_model.npy")
    ILLUMCOR_PATH = "/mnt/FNX/paracell2_outputs/CDH1_KO6/intermediate_outputs/" # intermediate directory for illumination correction and segmentation


    os.makedirs(ILLUMCOR_PATH, exist_ok=True)

    # Fit and save illumination correction
    illumcor = illumination.BaSiCPyWrapper(
        model_path=ILLUMCOR_MODEL_PATH,
        input_path=TEST_DIR,
        output_path=ILLUMCOR_PATH,
        channels=CHANNELS,
        n_workers=N_WORKERS
    )
    
    # Fit to all channels; save corrected images to INTERMEDIATE_DIR; save illumcor functions to INTERMEDIATE_DIR
    illumcor.fit_transform_all()
    illumcor.save(os.path.join(ILLUMCOR_PATH, "illumcor_funcs.npy"))

    # Set input directory to ILLUMCOR_PATH if processed images are to be loaded
    if ILLUMCOR and ILLUMCOR_PATH:
        # analysis will now load images from ILLUMCOR_PATH instead of raw images
        TEST_DIR = ILLUMCOR_PATH

    # Create OUTPUT_DIR if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load plate, either from scratch (dir) or from specified JSON file
    if FROM_SCRATCH:
        plate = manager.PlateFactory.from_dir(
            "Testing", TEST_DIR, divider="--", pattern="*3D Decon*.tif"
        )
    else:
        plate = pclio.PlateDeserializer.from_json(os.path.join(OUTPUT_DIR, "plate.json"))
        
    plate.set_output_dir(OUTPUT_DIR)
    plate.to_json(os.path.join(OUTPUT_DIR, "plate.json")) # initial save

    print(plate)
    print(plate.wells)
    print(f"\n\n{plate.get_well('Testing__Well__A1').fovs}")

    # deserialize plates from db/flatfile
    print("s")

    # load segmentor
    segmentor = segmentation.ThreeChannelCellposeSegmentor(
        model_path=MODEL_PATH,
        seg_chan1="FITC",
        seg_chan2="Cyan",
        seg_chan3="DAPI",
        output_path=OUTPUT_DIR,
        override=True
    )

    analyses = [analysis.BasicImageFeatureAnalysis(), analysis.MorphologyAnalysis(), dfe.DINOV2FeatureExtractor(), dfe.RGBDINOv2FeatureExtractor(), vision.TextureAnalysis()]
    # Segment and analyze wells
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
                        masks, outlines = segmentor.get_seg_outputs(fov)

        if ANALYZE_FOVS:
            # Analyze FOV in parallel
            if PARALLEL:
                fov_metadata_dicts = Parallel(n_jobs=N_WORKERS, backend='loky')(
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
