"""
File consisting of helper functions for previewing
classification results in the `variants_clustering` notebook.
"""
from typing import Union, Dict, Optional
import pandas as pd


CLINICAL_SIGNIFICANCE_COLOURS = {
    "Benign": "#00ff00",
    "WT": "blue",
    "Pathogenic": "red",
    "NC": "#eb9605"
}


def preview_well_data(data: Union[pd.Series, Dict], title: Optional[str] = None):
    """Converts a series or dict into a DF table of well data,
    in the format of our A to D, 1 to 6 plates.

    This is intended for notebook visualization of well data.

    Args:
        data(pd.Series | dict): Data for each well from A1 to D6.
        title(str, optional): Title to be printed.

    Returns:
        pd.DataFrame: DataFrame of well data. Empty wells\
            are filled with None or NaN.
    """
    if isinstance(data, pd.Series):
        index = data.index.tolist()
        values = data.values
    elif isinstance(data, dict):
        index = list(data.keys())
        values = list(data.values())
    else:
        raise ValueError("Input data must be a pandas Series or dictionary")

    max_letter = max(index, key=lambda x: ord(x[0]))[0]
    max_number = int(max(index, key=lambda x: int(x[1]))[1])

    # Create a dataframe of index letters and column numbers
    df_index = [
        chr(i) for i in range(ord("A"), ord(max_letter) + 1)
    ]
    df_data = {}
    for i in range(1, int(max_number) + 1):
        vals = []
        for letter in df_index:
            well = f"{letter}{i}"
            if well in index:
                vals.append(values[index.index(well)])
            else:
                vals.append(None)

        df_data[i] = vals

    if title is not None:
        print(title)
    return pd.DataFrame(df_data, index=df_index)
