install.packages("randomForest")
install.packages("class")

library(randomForest)
library(class)
spotify_raw <- read.csv("dataset.csv", stringsAsFactors = FALSE)

dim(spotify_raw)
names(spotify_raw)
head(spotify_raw)

spotify <- spotify_raw[, c(
  "track_id",
  "track_genre",
  "popularity",
  "danceability",
  "energy",
  "loudness",
  "tempo",
  "duration_ms"
)]

spotify$track_genre <- as.factor(spotify$track_genre)
spotify$duration_min <- spotify$duration_ms / 60000
spotify$duration_ms <- NULL
spotify <- na.omit(spotify)
dim(spotify)
summary(spotify)
colSums(is.na(spotify))

## EXPLORATORY ANALYSIS:
hist(
  spotify$popularity,
  main = "Distribution of Spotify Song Popularity",
  xlab = "Popularity"
)
# Popularity vs. danceability
plot(
  spotify$danceability,
  spotify$popularity,
  main = "Popularity vs. Danceability",
  xlab = "Danceability",
  ylab = "Popularity",
  pch = 20
)
# Popularity vs. energy
plot(
  spotify$energy,
  spotify$popularity,
  main = "Popularity vs. Energy",
  xlab = "Energy",
  ylab = "Popularity",
  pch = 20
)
# Popularity vs. loudness
plot(
  spotify$loudness,
  spotify$popularity,
  main = "Popularity vs. Loudness",
  xlab = "Loudness",
  ylab = "Popularity",
  pch = 20
)
# Popularity vs. tempo
plot(
  spotify$tempo,
  spotify$popularity,
  main = "Popularity vs. Tempo",
  xlab = "Tempo",
  ylab = "Popularity",
  pch = 20
)
# Popularity vs. duration
plot(
  spotify$duration_min,
  spotify$popularity,
  main = "Popularity vs. Duration",
  xlab = "Duration (minutes)",
  ylab = "Popularity",
  pch = 20
)


## TRAINING AND TEST SETS:
set.seed(1234)
all_ids <- unique(spotify$track_id)
train_ids <- sample(
  all_ids,
  size = floor(0.80 * length(all_ids))
)

##Separate training and testing data
train_all <- spotify[spotify$track_id %in% train_ids, ]
test_all <- spotify[!spotify$track_id %in% train_ids, ]
set.seed(1234)
fit_ids <- sample(
  unique(train_all$track_id),
  min(8000, length(unique(train_all$track_id)))
)
eval_ids <- sample(
  unique(test_all$track_id),
  min(2000, length(unique(test_all$track_id)))
)
train_data <- train_all[train_all$track_id %in% fit_ids, ]
test_data <- test_all[test_all$track_id %in% eval_ids, ]

## Check sample sizes
nrow(train_data)
nrow(test_data)


## Create indicator columns for genre
x_all <- model.matrix(
  ~ track_genre + danceability + energy +
    loudness + tempo + duration_min,
  data = spotify
)[, -1]

## Find rows belonging to training and testing data
train_rows <- which(spotify$track_id %in% fit_ids)
test_rows <- which(spotify$track_id %in% eval_ids)

## Predictor matrices
x_train <- x_all[train_rows, , drop = FALSE]
x_test <- x_all[test_rows, , drop = FALSE]

## Response variables
y_train <- spotify$popularity[train_rows]
y_test <- spotify$popularity[test_rows]

## Remove incomplete observations
valid_train <- complete.cases(x_train) & is.finite(y_train)
x_train <- x_train[valid_train, , drop = FALSE]
y_train <- y_train[valid_train]

valid_test <- complete.cases(x_test) & is.finite(y_test)
x_test <- x_test[valid_test, , drop = FALSE]
y_test <- y_test[valid_test]



## Remove predictors with no variation in training data
keep <- apply(x_train, 2, sd) > 0
x_train <- x_train[, keep, drop = FALSE]
x_test <- x_test[, keep, drop = FALSE]


## Multiple Linear Regression
lm_model <- lm(
  y_train ~ .,
  data = as.data.frame(x_train)
)

lm_predictions <- predict(
  lm_model,
  newdata = as.data.frame(x_test)
)
summary(lm_model)

## Random Forest
library(randomForest)
set.seed(123)
rf_model <- randomForest(
  x = as.data.frame(x_train),
  y = y_train,
  ntree = 50,
  mtry = 10,
  importance = TRUE
)

rf_predictions <- predict(
  rf_model,
  newdata = as.data.frame(x_test)
)

## KNN
if (!requireNamespace("FNN", quietly = TRUE)) {
  install.packages("FNN")
}
set.seed(123)

validation_ids <- sample(
  unique(train_data$track_id),
  floor(0.20 * length(unique(train_data$track_id)))
)

inner_train_rows <- which(
  !train_data$track_id %in% validation_ids
)

validation_rows <- which(
  train_data$track_id %in% validation_ids
)

x_inner <- x_train[inner_train_rows, , drop = FALSE]
x_validation <- x_train[validation_rows, , drop = FALSE]

y_inner <- y_train[inner_train_rows]
y_validation <- y_train[validation_rows]

column_sd <- apply(x_inner, 2, sd)

keep <- is.finite(column_sd) & column_sd > 0

x_inner <- x_inner[, keep, drop = FALSE]
x_validation <- x_validation[, keep, drop = FALSE]

## Standardize predictors
x_means <- colMeans(x_inner)
x_sds <- apply(x_inner, 2, sd)

x_inner_scaled <- scale(
  x_inner,
  center = x_means,
  scale = x_sds
)

x_validation_scaled <- scale(
  x_validation,
  center = x_means,
  scale = x_sds
)

## Test different k values
k_values <- c(5, 9, 15, 21, 31)

knn_errors <- numeric(length(k_values))

for (i in seq_along(k_values)) {
  predictions <- FNN::knn.reg(
    train = x_inner_scaled,
    test = x_validation_scaled,
    y = y_inner,
    k = k_values[i]
  )$pred
  
  knn_errors[i] <- sqrt(
    mean((y_validation - predictions)^2)
  )
}

# Find the best k
knn_results <- data.frame(
  k = k_values,
  RMSE = knn_errors
)
print(knn_results)
best_k <- k_values[which.min(knn_errors)]

## Final KNN model
x_means <- colMeans(x_train[, keep, drop = FALSE])
x_sds <- apply(x_train[, keep, drop = FALSE], 2, sd)

x_train_scaled <- scale(
  x_train[, keep, drop = FALSE],
  center = x_means,
  scale = x_sds
)

x_test_scaled <- scale(
  x_test[, keep, drop = FALSE],
  center = x_means,
  scale = x_sds
)

knn_predictions <- FNN::knn.reg(
  train = x_train_scaled,
  test = x_test_scaled,
  y = y_train,
  k = best_k
)$pred

## MODEL EVALUATION
calculate_metrics <- function(actual, predicted) {
  
  rmse <- sqrt(mean((actual - predicted)^2))
  mae <- mean(abs(actual - predicted))
  r_squared <- 1 - sum((actual - predicted)^2) /
    sum((actual - mean(actual))^2)
  
  return(c(RMSE = rmse, MAE = mae, R_squared = r_squared))
}

## Model metrics
lm_metrics <- calculate_metrics(y_test, lm_predictions)
rf_metrics <- calculate_metrics(y_test, rf_predictions)
knn_metrics <- calculate_metrics(y_test, knn_predictions)

## Combine results into one table
results <- data.frame(
  Model = c("Linear Regression", "Random Forest", "KNN"),
  RMSE = c(lm_metrics[1], rf_metrics[1], knn_metrics[1]),
  MAE = c(lm_metrics[2], rf_metrics[2], knn_metrics[2]),
  R_squared = c(lm_metrics[3], rf_metrics[3], knn_metrics[3])
)
## Display results
print(results)

## ACTUAL VS. PREDICTED PLOTS:
prediction_data <- data.frame(
  Actual = y_test,
  Linear_Regression = lm_predictions,
  Random_Forest = rf_predictions,
  KNN = knn_predictions
)

## Linear Regression
plot(
  prediction_data$Actual,
  prediction_data$Linear_Regression,
  main = "Linear Regression: Actual vs. Predicted",
  xlab = "Actual Popularity",
  ylab = "Predicted Popularity",
  pch = 16
)
abline(0, 1, col = "red", lwd = 2)

## Random Forest
plot(
  prediction_data$Actual,
  prediction_data$Random_Forest,
  main = "Random Forest: Actual vs. Predicted",
  xlab = "Actual Popularity",
  ylab = "Predicted Popularity",
  pch = 16
)
abline(0, 1, col = "red", lwd = 2)

## KNN
plot(
  prediction_data$Actual,
  prediction_data$KNN,
  main = "KNN: Actual vs. Predicted",
  xlab = "Actual Popularity",
  ylab = "Predicted Popularity",
  pch = 16
)
abline(0, 1, col = "red", lwd = 2)




