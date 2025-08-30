
import streamlit as st, pandas as pd, joblib, json, io
st.set_page_config(page_title="Google - Isolated Sign Language Recognition", layout="centered")
st.title("Google - Isolated Sign Language Recognition")
fi = json.load(open("feature_info.json"))
clf = joblib.load("model.pkl")
def tmpl():
    cols = fi["num"] + fi["cat"]
    return pd.DataFrame(columns=cols).to_csv(index=False).encode()
st.download_button("Download template CSV", tmpl(), file_name="template.csv")
f = st.file_uploader("Upload CSV", type=["csv"])
if f is not None:
    df = pd.read_csv(f)
    if df.shape[1] == 0:
        import numpy as np
        df = pd.DataFrame([[0]], columns=fi["num"][:1] if fi["num"] else ["x0"])
    preds = clf.predict(df)
    out = df.copy()
    out["prediction"] = preds
    buf = io.BytesIO()
    out.to_csv(buf, index=False)
    st.dataframe(out.head(50))
    st.download_button("Download predictions", buf.getvalue(), file_name="predictions.csv")
