from mpl_toolkits.mplot3d import Axes3D

X3 = df[['Age',
         'Annual Income (k$)',
         'Spending Score (1-100)']]

kmeans3 = KMeans(n_clusters=5,
                 random_state=42)

df['Cluster3D'] = kmeans3.fit_predict(X3)

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111,
                     projection='3d')

ax.scatter(
    X3['Age'],
    X3['Annual Income (k$)'],
    X3['Spending Score (1-100)'],
    c=df['Cluster3D']
)

ax.set_xlabel('Age')
ax.set_ylabel('Income')
ax.set_zlabel('Spending')
plt.show()