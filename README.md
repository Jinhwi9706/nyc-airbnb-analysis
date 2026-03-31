🗽 NYC Airbnb Booking Analysis
Analyzing New York City Airbnb listings to identify what drives booking activity — using clustering, classification models, and anomaly detection.

Overview
This project uses Inside Airbnb's NYC dataset (36,445 listings) to answer the question:
"What makes an Airbnb listing get booked in New York City?"
Rather than predicting price, this analysis focuses on booking activity (is_booked) — whether a listing has recorded any occupancy over the past year. The project combines unsupervised learning (clustering) and supervised learning (classification) to uncover patterns across NYC's five boroughs.

Tech Stack
LayerToolsData ProcessingPython, pandas, NumPyMachine Learningscikit-learn, XGBoostAnomaly DetectionIsolation ForestVisualizationmatplotlib, seaborn

Dataset
Source: Inside Airbnb — New York City

36,445 listings
85 original features → 41 after preprocessing
Target variable: is_booked (1 = booked, 0 = not booked)
Class distribution: 70% not booked / 30% booked


Project Structure
nyc-airbnb-analysis/
│
├── nyc_airbnb_analysis.ipynb   # Full analysis notebook
├── listings.csv                # Raw data from Inside Airbnb
└── README.md

Analysis Pipeline
1. Exploratory Data Analysis

Removed 14 fully empty columns and high-cardinality text features
Binary encoding for t/f columns (superhost, identity verified, etc.)
One-hot encoding for borough, room type, and property type
Median imputation for missing numeric values

Key EDA findings:

Staten Island and Queens show higher avg occupancy than Manhattan
Shared rooms have the highest booking rate despite being the smallest segment
Hotel rooms on Airbnb have the lowest occupancy — guests prefer home-style listings

2. K-Means Clustering (k=4)
Four distinct listing profiles identified:
ClusterProfileSizeAvg Occupancy0Long-term rentals (min_nights ~30)25,61710.9 days1High-demand short-term rentals5,739210.8 days2Large listings, corporate hosts3,99533.4 days3Low-rated listings (rating ~3.2)1,09425.6 days

Notable: Cluster separation is driven more by operational characteristics (minimum nights, review count) than by location — meaning where a listing is matters less than how it's managed.

3. Classification Models
ModelAccuracyNotesLogistic Regression83.3%BaselineRandom Forest92.6%Final modelXGBoost92.5%Near-identical to RF
Random Forest selected as final model. class_weight='balanced' applied to handle 70/30 class imbalance.
Top predictors (Feature Importance):

reviews_per_month — strongest signal by far
availability_365 / availability_eoy
number_of_reviews
host_is_superhost
minimum_nights

4. Anomaly Detection (Isolation Forest)

1,823 anomalous listings identified (5% contamination rate)
Anomalies concentrated in central Manhattan
Anomalies show higher avg occupancy (57.7 vs 44.6 days) — these are atypical high-demand properties, not poor performers


Key Findings

Reviews drive bookings: reviews_per_month is the strongest predictor — active, well-reviewed listings dominate occupancy regardless of location
Operations > Location: Cluster separation is driven by minimum nights and review count, not borough
Long-term rentals dominate (70%): Most listings have near-zero occupancy, likely due to 30+ day minimum night requirements — possibly related to NYC short-term rental regulations
Anomalies are high-value outliers: Unusual listings in Manhattan tend to be large, high-demand properties concentrated in tourist-heavy areas
