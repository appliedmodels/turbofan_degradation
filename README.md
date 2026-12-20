# Predicting the remaining useful life of turbofan engines

*An LSTM on the NASA C-MAPSS data set FD001*

## Problem and data

We want to model the remaining useful life (RUL) of an aircraft gas turbine engine based on engine settings and engine sensor readings. The data is simulated by NASA's C-MAPSS program and follows a set of engines over their life. The results therefore apply to this benchmark and say nothing about the performance on real aircraft engines.

We use data set FD001 with one fault mode. We have a training data set and a test dataset. The training dataset shows engine behaviour until failure while the test dataset stops earlier. This is where the model has to predict the remaining life cycle. For modelling purposes we will split the training data by engine into a training set of 80 engines and a validation set of 20 engines. We split by engine and not by row, because consecutive cycles of one engine are almost identical: the model would otherwise be validated on data it has practically seen. The ultimate model test will be done by the test data which the model has not seen during training.

The data is composed of the following variables:

- **unit**: the number of a turbofan engine
- **cycle**: the flight number, counted from the engine's first recorded flight
- **setting_1, setting_2, setting_3**: values of the engine settings
- **RUL**: remaining useful life. It is the number of flight cycles an engine has left before simulated failure.
- **sensor_x**: (x takes values from 1 to 21) sensor reading

## Selecting the sensors and the target

The modelling process starts with checking which sensors are relevant for engine deterioration. We check this by calculating the correlation between the RUL and each sensor variable. We use the absolute value of the Spearman correlation with a threshold of 0.5: sensor variables above 0.5 are included in the modelling, and we drop the other variables. For the FD001 dataset we keep 12 of the 21 sensor variables. The engine settings are also used as input. They are not part of the correlation selection.

Besides selecting the sensors, we also have to prepare the target. Early in an engine's life the sensors show hardly any sign of degradation, so the exact RUL cannot be derived from them. We therefore limit the RUL to a maximum of 125 cycles, as explained below.

## Why the RUL is right-censored at 125

Far from failure, the sensor readings hardly change, so they can hardly tell an engine with 150 cycles left from one with 200. We therefore right-censor the RUL value: every value above the limit is set to the limit.

We did not take the right-censor limit from the literature but measured it. For each number of cycles r from failure, we trained a logistic regression to distinguish sensor readings at RUL = r from readings at RUL = r + 20, using 10-cycle averages of the 12 selected sensors. Performance is expressed as the area under the ROC curve (AUC), where 1 means perfect separation and 0.5 means pure chance. Every engine was scored by a model that had not seen it during training (5-fold cross-validation, split by engine), and the uncertainty was estimated with a bootstrap over engines.

Up to 115 cycles before failure, the AUC is clearly above chance. From 125 cycles on, it is about 0.5: this model can no longer see a difference in sensor readings 20 cycles from each other. We therefore set the limit at 125.

The outcome is a range rather than one exact value. When we vary the smoothing (averages of 5, 10 and 20 cycles), the largest distance at which a difference of 20 cycles is still visible is 110 to 115 cycles. Because we measured in steps of 5 cycles, the difference disappears somewhere between 110 and 120 cycles. Averaging over past cycles shifts these values down by up to half the averaging period. Corrected for this, the range is roughly 110 to 125 cycles. We take the upper end: a limit that is too low discards information the sensors still contain, while a limit that is slightly too high only adds some noise to the target.

The limit is a modelling choice based on this experiment, not a physical boundary beyond which degradation cannot be detected. It depends on the chosen difference: a difference of 10 cycles is visible only up to 75 to 90 cycles (before correction). It has not yet been confirmed in the prediction model itself.

## Preparing the input

The sensors have very different scales. We therefore standardise each input variable: we subtract its mean and divide by its standard deviation. Both are calculated on the 80 training engines only and then applied unchanged to the validation and test engines. Otherwise, information about engines the model should not know would enter the training.

The model does not receive single cycles but windows of consecutive cycles. This gives it enough history to average out sensor noise and to see the trend. A window contains at most 30 cycles, because the shortest engine in the test dataset has 31. A longer window would mean leaving engines out or filling the gap with data that was never measured. Because degradation is a slow process compared with the noise from cycle to cycle, a wider window should give more stable predictions. We therefore use the widest window the data allows: 30 cycles.

Only complete windows are used. The first prediction for an engine is therefore made at cycle 30. The 29 cycles before that have no prediction of their own, but they are part of the first windows. No padding is needed.

## The model: an LSTM

Predicting the RUL requires a memory function. A single cycle shows the state of an engine, but not how it got there: two engines can have the same sensor readings while one is stable and the other is deteriorating quickly. We therefore use an LSTM (Long Short-Term Memory), a neural network designed for sequences.

The LSTM reads the 30 cycles of a window in order and updates an internal memory after each cycle. Three gates control this memory: the forget gate decides what is dropped, the input gate what is added, and the output gate what is passed on. The gates are not set by hand but learned during training. This allows the model to ignore temporary noise and to retain a trend. The memory covers one window only: it starts empty for each new window.

The network consists of two LSTM layers with 96 and 48 units, followed by a dense layer of 32 units and an output layer that returns one number, the predicted RUL. The two LSTM layers have different tasks. The first passes on its output for every cycle and so turns the raw readings into a more useful description of each cycle. The second reads that sequence and condenses the whole window into 48 numbers, from which the RUL is calculated. We did not test whether a single layer would perform equally well.

The network is built in Keras and has about 72,000 parameters. The input is a window of 30 cycles with 15 variables: 12 sensors and 3 engine settings.

The model is trained on the right-censored RUL with the mean squared error as loss function. Two measures limit overfitting. Dropout randomly switches off 30% of the signals from the dense layer during training. Early stopping ends the training when the error on the 20 validation engines no longer improves, and restores the best version of the model. Because the model never sees a RUL above 125 during training, its predictions are limited to 125 as well.

## Results

During training, the model was checked on the 20 validation engines. The best version was reached after 10 epochs, with a root mean squared error (RMSE) of 13.4 cycles. This error is calculated over all windows of these engines, against the RUL limited to 125. It was used only to steer the training: when to lower the learning rate and when to stop.

The final test uses the 100 test engines, which played no part in the training. The model makes one prediction per engine, based on its last 30 cycles, and is compared with the true, unlimited RUL. We compare the LSTM with two simpler models: one that always predicts the average RUL, and a linear regression on the last cycle only. Besides the RMSE we report the NASA score, which penalises late predictions more heavily than early ones. For both measures, lower is better.

The NASA score is the sum of a penalty over all test engines, where d is the predicted minus the true RUL:

- too early (d < 0): exp(−d / 13) − 1
- too late (d ≥ 0): exp(d / 10) − 1

| Model | RMSE (cycles) | NASA score |
|---|---:|---:|
| Average RUL | 41.8 | 18,062 |
| Linear regression | 22.4 | 1,071 |
| LSTM | 15.3 | 458 |

The regression nearly halves the error of the average, which shows that the sensors carry much of the information. The LSTM reduces the error by a further 32%, which justifies the more complex model.

![Predicted against true RUL for the 100 test engines](images/lstm_predictions.png)

*Each point is one test engine. On the dashed line, the prediction is perfect. Points above it are predicted too late, points below it too early.*

The error depends strongly on how close an engine is to failure:

| True RUL (cycles) | Engines | RMSE (cycles) | Largest error (cycles) |
|---|---:|---:|---:|
| up to 25 | 19 | 4.0 | 10.8 |
| 26 to 50 | 14 | 10.4 | 25.0 |
| 51 to 125 | 56 | 17.0 | 43.1 |
| above 125 | 11 | 22.4 | 32.3 |

The model is most accurate close to failure: for engines with at most 25 cycles left, the RMSE is only 4 cycles. Further from failure the error increases. Above 125 cycles, part of the error is unavoidable, because the predictions are limited to 125.

## Where the model fails

Four of the five largest errors are predictions that are too late: the engines had 57 to 77 cycles left, while the model predicted 100 to 120. The linear regression is wrong on the same engines in the same direction. This suggests that their sensors hardly showed the wear yet, but we did not investigate this further.

## Limitations

- The results are based on one data set with one fault mode, one split and one training run. Another run will give a slightly different error.
- The sensor selection and the limit of 125 were determined on all 100 training engines, including the 20 validation engines. For the sensors this makes no difference: repeating the selection on the 80 training engines alone gives the same 12 sensors. The limit of 125 was not repeated in this way, so the validation error may still be slightly too favourable. The test engines were not used for either choice.
- The model cannot predict more than 125 cycles, so engines with a longer remaining life are always underestimated.
- The limit of 125 was measured with a simple model and has not been tested against other limits in the LSTM.
- The LSTM sees 30 cycles and the regression only one. The comparison does not show whether the gain comes from the memory or from the LSTM being non-linear.

## Files in this repository

**rul_limit_notebook.py:** the analysis behind the limit of 125 cycles (logistic regression, AUC per distance from failure, bootstrap and robustness check).\
**turbofan_lstm_notebook.py:** loading the data, selecting the sensors, training the LSTM, the comparison with simpler models, and the graph.\
**rul_windowing.py:** splits the engines, scales the variables and cuts the 30-cycle windows. It is used by the LSTM notebook.\

## Use of AI

The code and the text of this project were developed with the assistance of an AI tool (Claude, Anthropic). The author made the modelling choices, ran the code, reviewed the results and the text, and takes full responsibility for the content.

# Data Citation
Data Set Citation: A. Saxena and K. Goebel (2008). “Turbofan Engine Degradation Simulation Data Set”, NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA

https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
