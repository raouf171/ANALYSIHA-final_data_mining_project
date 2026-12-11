
import pandas as pd
from scipy.io import arff
import io


def load_dataset(uploaded_file):

    file_name = uploaded_file.name.lower()

    try:
        # CSV
        if file_name.endswith(".csv"):
            df = pd.read_csv(uploaded_file, sep=None, engine="python")

        # Excel
        elif file_name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)

        # ARFF
        elif file_name.endswith(".arff"):
            data, metadata = arff.loadarff(uploaded_file)

            df = pd.DataFrame(data)

            # Convert byte strings to normal strings
            for col in df.select_dtypes([object]).columns:
                df[col] = df[col].apply(
                    lambda x: x.decode("utf-8")
                    if isinstance(x, bytes) else x
                )

        else:
            raise ValueError("Unsupported file format")

        return df

    except Exception as e:
        raise ValueError(f"Error loading dataset  , try again : {e}")
