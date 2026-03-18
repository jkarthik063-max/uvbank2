
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans

st.set_page_config(page_title="Universal Bank AI Dashboard", layout="wide")

st.title("Universal Bank – AI Marketing Intelligence Platform")

# Load dataset safely
df = pd.read_csv("UniversalBank.csv")
df.columns = df.columns.str.strip()

# Drop problematic columns safely
data = df.drop(columns=["ID","ZIPCode","ZIP Code"], errors="ignore")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
"Executive Overview",
"Descriptive Analytics",
"Customer Segmentation",
"Model Evaluation",
"Predict New Customers"
])

# ---------------- EXECUTIVE OVERVIEW ----------------
with tab1:

    st.header("Key Marketing Insights")

    col1,col2,col3 = st.columns(3)

    col1.metric("Total Customers", df.shape[0])
    col2.metric("Loan Acceptance Rate", f"{df['Personal Loan'].mean()*100:.2f}%")
    col3.metric("Average Customer Income", f"${df['Income'].mean():.2f}K")

    fig = px.pie(df,
                 names="Personal Loan",
                 title="Loan Acceptance Distribution",
                 color="Personal Loan",
                 color_discrete_map={0:"#2E86AB",1:"#F26419"})
    st.plotly_chart(fig,use_container_width=True)

    st.info("Only a small fraction of customers accept personal loans, highlighting the need for targeted campaigns.")

# ---------------- DESCRIPTIVE ANALYTICS ----------------
with tab2:

    st.header("Customer Behaviour Insights")

    col1,col2 = st.columns(2)

    with col1:
        fig = px.scatter(df, x="Income", y="CCAvg", color="Personal Loan",
                         title="Income vs Credit Card Spending")
        st.plotly_chart(fig,use_container_width=True)

    with col2:
        fig = px.histogram(df, x="Age", color="Personal Loan",
                           title="Age Distribution vs Loan Acceptance",
                           barmode="overlay")
        st.plotly_chart(fig,use_container_width=True)

    col3,col4 = st.columns(2)

    with col3:
        fig = px.box(df, x="Education", y="Income", color="Personal Loan",
                     title="Income by Education Level")
        st.plotly_chart(fig,use_container_width=True)

    with col4:
        family_df = df.groupby("Family")["Personal Loan"].mean().reset_index()
        fig = px.bar(family_df, x="Family", y="Personal Loan",
                     title="Loan Acceptance Rate by Family Size")
        st.plotly_chart(fig,use_container_width=True)

# ---------------- SEGMENTATION ----------------
with tab3:

    st.header("Customer Segmentation (K-Means)")

    seg_data = df[["Income","CCAvg","Age"]]

    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(seg_data)

    seg_data["Cluster"] = clusters

    fig = px.scatter(seg_data,
                     x="Income",
                     y="CCAvg",
                     color="Cluster",
                     title="Customer Segments")
    st.plotly_chart(fig,use_container_width=True)

    st.write("Segments help identify high-value customer groups for targeted campaigns.")

# ---------------- MODEL TRAINING ----------------
with tab4:

    st.header("Model Performance")

    X = data.drop("Personal Loan", axis=1)
    y = data["Personal Loan"]

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)

    models = {
    "Decision Tree":DecisionTreeClassifier(),
    "Random Forest":RandomForestClassifier(),
    "Gradient Boosting":GradientBoostingClassifier()
    }

    results=[]
    roc_data={}

    for name,model in models.items():

        model.fit(X_train,y_train)
        preds=model.predict(X_test)
        probs=model.predict_proba(X_test)[:,1]

        acc=accuracy_score(y_test,preds)
        prec=precision_score(y_test,preds)
        rec=recall_score(y_test,preds)
        f1=f1_score(y_test,preds)

        results.append([name,acc,prec,rec,f1])

        fpr,tpr,_=roc_curve(y_test,probs)
        roc_auc=auc(fpr,tpr)
        roc_data[name]=(fpr,tpr,roc_auc)

        cm=confusion_matrix(y_test,preds)

        fig = px.imshow(cm, text_auto=True,
                        title=f"{name} Confusion Matrix",
                        labels=dict(x="Predicted", y="Actual"))
        st.plotly_chart(fig,use_container_width=True)

    results_df=pd.DataFrame(results,columns=["Model","Accuracy","Precision","Recall","F1 Score"])
    st.dataframe(results_df)

    fig = go.Figure()

    for name,(fpr,tpr,roc_auc) in roc_data.items():
        fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=f"{name} AUC={roc_auc:.2f}"))

    fig.add_shape(type="line",line=dict(dash="dash"),x0=0,x1=1,y0=0,y1=1)

    fig.update_layout(title="ROC Curve Comparison",
                      xaxis_title="False Positive Rate",
                      yaxis_title="True Positive Rate")

    st.plotly_chart(fig,use_container_width=True)

    # Feature Importance from Random Forest
    rf = RandomForestClassifier()
    rf.fit(X_train,y_train)

    importance = pd.DataFrame({
        "Feature":X.columns,
        "Importance":rf.feature_importances_
    }).sort_values(by="Importance",ascending=False)

    fig = px.bar(importance,
                 x="Importance",
                 y="Feature",
                 orientation="h",
                 title="Feature Importance (Drivers of Loan Acceptance)")

    st.plotly_chart(fig,use_container_width=True)

# ---------------- PREDICTION ----------------
with tab5:

    st.header("Predict Loan Acceptance for New Customers")

    uploaded = st.file_uploader("Upload CSV file",type=["csv"])

    if uploaded:

        new_df = pd.read_csv(uploaded)
        new_df.columns = new_df.columns.str.strip()

        model = RandomForestClassifier()
        model.fit(X,y)

        features = new_df.drop(columns=["ID","ZIPCode","ZIP Code"], errors="ignore")

        probs = model.predict_proba(features)[:,1]
        preds = model.predict(features)

        new_df["Loan Probability"] = probs
        new_df["Predicted Personal Loan"] = preds

        st.dataframe(new_df)

        csv = new_df.to_csv(index=False).encode("utf-8")

        st.download_button("Download Results",csv,"loan_predictions.csv","text/csv")
