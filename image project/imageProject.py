import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from skimage.feature import hog
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import silhouette_score
import random

# Images Acquisition
img_array = np.load('lr_train.npy')  
img_array_500 = img_array[:500]  

np.save('img_array_500.npy', img_array_500)

print('LR_TRAIN shape:', img_array_500.shape)
print("LR_TRAIN dtype:", img_array_500.dtype)
print("Number of images:", len(img_array_500))

plt.imshow(img_array_500[0], cmap='jet')
plt.title('original image')
plt.show()

# Image Enhancement
enhanced_images = []

for img in img_array_500:
    normalized = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
    smoothed = cv2.GaussianBlur(normalized, (1, 1), 0)
    resized_image = cv2.resize(smoothed, (400, 400))
    enhanced_images.append(resized_image)

enhanced_images = np.array(enhanced_images)

plt.imshow(enhanced_images[0], cmap='jet')
plt.title('enhanced images')
plt.show()

# Image Segmentation
canny_images = []  # Canny edge-detected images
segmented_images = []  # Thresholded images

for img in enhanced_images:
    edges = cv2.Canny(img, 15, 45)
    canny_images.append(edges)
    _, segmented_image = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY)
    segmented_images.append(segmented_image)

canny_features = [img.flatten() for img in canny_images]  # Flatten to 1D
segmented_features = [img.flatten() for img in segmented_images]  # Flatten to 1D

plt.imshow(canny_images[0], cmap='jet')
plt.title('canny image')
plt.show()

plt.imshow(segmented_images[0], cmap='jet')
plt.title('segmented image')
plt.show()

# Convert lists to numpy arrays
canny_features = np.array(canny_features)
segmented_features = np.array(segmented_features)


# Feature Extraction (HOG)
hog_features = []
hog_images = []  # List to store HOG visualizations

for img in enhanced_images:
    fd, hog_image = hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), visualize=True)
    hog_features.append(fd)
    hog_images.append(hog_image)  # Store the hog_image for visualization

# Now display the HOG image
plt.imshow(hog_images[0], cmap='jet')  # Visualize the HOG image
plt.title('HOG Image')
plt.show()

# Combine all features for clustering
combined_features = np.concatenate([hog_features, canny_features, segmented_features], axis=1)

# Elbow Method to Determine Optimal Number of Clusters
wcss = []  # Within-Cluster Sum of Squares
for i in range(1, 11):  # Testing cluster sizes from 1 to 10
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(combined_features)
    wcss.append(kmeans.inertia_)  # Append the sum of squared distances to the list

# Plotting the Elbow Curve
plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--', color='b')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS (Within-Cluster Sum of Squares)')
plt.xticks(range(1, 11))
plt.grid()
plt.show()

# Choose Optimal Clusters (based on your analysis of elbow and silhouette score)
optimal_clusters = 6  # You can replace this based on your analysis

# KMeans Clustering
kmeans = KMeans(n_clusters=optimal_clusters, random_state=42)
kmeans.fit(combined_features)

image_clusters = kmeans.predict(combined_features)


# Visualize Clusters
def visualize_clusters(images, labels, n_clusters, n_images_per_cluster=5):
    plt.figure(figsize=(15, n_clusters * 3))
    for cluster in range(n_clusters):
        cluster_images = [images[i] for i in range(len(images)) if labels[i] == cluster]
        selected_images = random.sample(cluster_images, min(n_images_per_cluster, len(cluster_images)))
        for j, img in enumerate(selected_images):
            plt.subplot(n_clusters, n_images_per_cluster, cluster * n_images_per_cluster + j + 1)
            plt.imshow(img, cmap='jet')
            plt.axis('off')
            plt.title(f"Cluster {cluster}")
    plt.tight_layout()  
    plt.show()

visualize_clusters(enhanced_images, image_clusters, n_clusters=optimal_clusters, n_images_per_cluster=5)

# Classification
X = combined_features  # Features
y = image_clusters  # Labels

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Random Forest Classifier
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# Evaluate the classifier
accuracy = clf.score(X_test, y_test)
print("Random Forest Classifier Accuracy:", accuracy)

# Predict new clusters
new_image_features = combined_features[:10]  
predictions = clf.predict(new_image_features)
print("Predicted clusters:", predictions)

