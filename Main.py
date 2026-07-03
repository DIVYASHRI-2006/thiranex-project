import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

st.title("Customer Segmentation Dashboard")

df = pd.read_csv("Mall_Customers.csv")

# KPIs

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    len(df)
)

col2.metric(
    "Average Income",
    round(df['Annual Income (k$)'].mean(),2)
)

col3.metric(
    "Average Spending Score",
    round(df['Spending Score (1-100)'].mean(),2)
)

# Dataset

st.subheader("Dataset Preview")
st.dataframe(df.head())

# K Value

k = st.sidebar.slider(
    "Select Number of Clusters",
    2,
    10,
    5
)

X = df[
    ['Annual Income (k$)',
     'Spending Score (1-100)']
]

kmeans = KMeans(
    n_clusters=k,
    random_state=42
)

df['Cluster'] = kmeans.fit_predict(X)

# 2D Visualization

st.subheader("2D Customer Segmentation")

fig2d = px.scatter(
    df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    color=df['Cluster'].astype(str),
    hover_data=['CustomerID']
)

st.plotly_chart(
    fig2d,
    use_container_width=True
)

# 3D Visualization

st.subheader("Interactive 3D Visualization")

fig3d = px.scatter_3d(
    df,
    x='Age',
    y='Annual Income (k$)',
    z='Spending Score (1-100)',
    color=df['Cluster'].astype(str),
    hover_data=['CustomerID']
)

st.plotly_chart(
    fig3d,
    use_container_width=True
)

# Cluster Summary

st.subheader("Cluster Summary")

summary = df.groupby(
    'Cluster'
).mean(numeric_only=True)

st.dataframe(summary)

# Customer Search

st.subheader("Customer Search")

customer_id = st.number_input(
    "Enter Customer ID",
    min_value=1,
    max_value=int(df['CustomerID'].max())
)

if st.button("Find Customer"):

    result = df[
        df['CustomerID'] == customer_id
    ]

    st.dataframe(result)

# Download

csv = df.to_csv(index=False)

st.download_button(
    "Download Result",
    csv,
    "Customer_Segmentation_Result.csv",
    "text/csv"
)