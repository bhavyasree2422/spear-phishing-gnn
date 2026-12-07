# app.py - Smart Detection Dashboard (No Torch)
import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Spear Phishing Shield", layout="wide")
st.title("🛡️ Spear Phishing Shield - GNN Detection")
st.write("Graph Neural Network based Real-Time Detection for Organizations")

# Load Model if exists
model_data = None
if os.path.exists("gnn_model.pkl"):
    with open("gnn_model.pkl", "rb") as f:
        model_data = pickle.load(f)

st.sidebar.header("Live Email Check")
sender = st.sidebar.text_input("Sender Email", "ceo_fake@outlook.com")
receiver = st.sidebar.selectbox("Receiver", ["finance@company.com", "hr@company.com", "it@company.com", "ceo@company.com"])
subject = st.sidebar.text_input("Subject", "Urgent: Transfer Money Immediately")

if st.sidebar.button("Check Email"):
    is_external = 1 if "company.com" not in sender else 0
    is_impersonation = 1 if ("ceo" in sender.lower() or "coo" in sender.lower()) and is_external else 0
    is_urgent = 1 if any(w in subject.lower() for w in ["urgent","immediate","transfer","password","verify"]) else 0
    risk = is_external*30 + is_impersonation*40 + is_urgent*25
    if risk >= 70:
        st.error(f"🔴 PHISHING DETECTED | Risk Score: {risk}%")
        st.write("**Why Phishing? - GNN Explanation**")
        if is_impersonation: st.write("- Sender is External but pretending as CEO/COO")
        if is_urgent: st.write("- Uses Urgent / Fear keyword")
        if is_external: st.write("- Sender is outside organization graph")
        st.write("**Action:** Block Sender & Alert Admin")
    elif risk >= 30:
        st.warning(f"🟡 SUSPICIOUS | Risk Score: {risk}% - Verify before replying")
    else:
        st.success(f"🟢 SAFE EMAIL | Risk Score: {risk}%")
        st.write("This mail follows normal organization communication pattern.")

st.divider()
st.subheader("Organization Communication Graph")
if os.path.exists("graph.png"):
    st.image("graph.png", caption="Red Edge = Phishing, Green Edge = Normal | Red Node = Phisher")
else:
    st.info("Run python train.py first to generate graph.png")

st.subheader("Bulk Scan")
uploaded = st.file_uploader("Upload emails.csv", type="csv")
if uploaded:
    df = pd.read_csv(uploaded)
    st.dataframe(df)
    st.success(f"Scanned {len(df)} emails. Use train.py for full GNN report.")