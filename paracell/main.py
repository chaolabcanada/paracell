import os
import sys
import cProfile

from tqdm.auto import tqdm
import paradata
import manager
import segmentation
import improcess
import analysis

def main():
    TEST_DIR = "/mnt/DQX/microscopy_data_raw/CDH1_Images/CDH1_KO5/Screen_001/processed"
    OUTPUT_DIR = "/mnt/FNX/paracell2_outputs/CDH1_KO5"
    CHANNELS = ["DAPI", "Cyan", "Cy3", "Cy5", "FITC"]

    # Create OUTPUT_DIR if not exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    plate = manager.PlateFactory.from_dir(
        "Testing", TEST_DIR, divider="--", pattern="*3D Decon*.tif"
    )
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

    for well in plate.wells:
        well: paradata.Well
        for fov in tqdm(well.fovs):
            fov.load_channels(
                parent_path=TEST_DIR,
                divider="--3D Decon_",
                suffixes=CHANNELS
            )

            manager.FOVManager.construct_cells(
                fov=fov,
                segmentor=segmentor,
                parallel=False
            )

            for cell in fov.cells:
                for curr_analysis in analyses:
                    curr_analysis.analyze_cell(cell, fov)
            
            fov.to_csv(os.path.join(OUTPUT_DIR, f"{fov.prefix}_cells.csv"))
            fov.to_json(os.path.join(OUTPUT_DIR, f"{fov.prefix}_imdata.json"))

            del fov

    plate.to_json(os.path.join(OUTPUT_DIR, "plate.json"))

if __name__ == "__main__":
    main()
    # cProfile.run("main()", sort="cumtime")
