import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

st.title("Customer Segmentation & Recommendation Dashboard")

# -----------------------------------
# LOAD DATA
# -----------------------------------

df = pd.read_csv("Mall_Customers.csv")

# -----------------------------------
# KPI SECTION
# -----------------------------------

st.subheader("Dashboard Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    len(df)
)

col2.metric(
    "Average Income",
    round(df['Annual Income (k$)'].mean(), 2)
)

col3.metric(
    "Average Spending Score",
    round(df['Spending Score (1-100)'].mean(), 2)
)

# -----------------------------------
# DATASET PREVIEW
# -----------------------------------

st.subheader("Dataset Preview")

st.dataframe(df.head(10))

# -----------------------------------
# CLUSTER SELECTION
# -----------------------------------

st.sidebar.header("Settings")

k = st.sidebar.slider(
    "Select Number of Clusters",
    2,
    10,
    5
)

# -----------------------------------
# K-MEANS
# -----------------------------------

X = df[
    [
        'Annual Income (k$)',
        'Spending Score (1-100)'
    ]
]

kmeans = KMeans(
    n_clusters=k,
    random_state=42
)

df['Cluster'] = kmeans.fit_predict(X)

score = silhouette_score(
    X,
    df['Cluster']
)

st.sidebar.success(
    f"Silhouette Score: {score:.3f}"
)

# -----------------------------------
# 2D CLUSTER VISUALIZATION
# -----------------------------------

st.subheader("2D Customer Segmentation")

fig2d = px.scatter(
    df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    color=df['Cluster'].astype(str),
    hover_data=['CustomerID'],
    title="Customer Clusters"
)

st.plotly_chart(
    fig2d,
    use_container_width=True
)

# -----------------------------------
# 3D VISUALIZATION
# -----------------------------------

st.subheader("Interactive 3D Customer Segmentation")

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

# -----------------------------------
# CUSTOMER SEGMENT DISTRIBUTION
# -----------------------------------

st.subheader("Customer Segment Distribution")

cluster_count = df['Cluster'].value_counts()

fig_pie = px.pie(
    values=cluster_count.values,
    names=cluster_count.index,
    title="Cluster Distribution"
)

st.plotly_chart(
    fig_pie,
    use_container_width=True
)

# -----------------------------------
# CLUSTER SUMMARY
# -----------------------------------

st.subheader("Cluster Summary")

summary = df.groupby(
    'Cluster'
).mean(numeric_only=True)

st.dataframe(summary)

# -----------------------------------
# CUSTOMER SEARCH
# -----------------------------------

st.subheader("Customer Search")

customer_id = st.number_input(
    "Enter Customer ID",
    min_value=1,
    max_value=int(df['CustomerID'].max()),
    value=1
)

if st.button("Search Customer"):

    result = df[
        df['CustomerID'] == customer_id
    ]

    st.dataframe(result)

# -----------------------------------
# DOWNLOAD RESULTS
# -----------------------------------

st.subheader("Download Results")

csv = df.to_csv(index=False)

st.download_button(
    label="Download Segmentation Report",
    data=csv,
    file_name="Customer_Segmentation_Result.csv",
    mime="text/csv"
)

st.success("Dashboard Loaded Successfully")