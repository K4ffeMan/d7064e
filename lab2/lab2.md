# Object tracking with event camera


## Task 1

Use `detected_angles.csv` as the input file, `detected_angles.csv` consists of two columns frame and angle degree. First, load in the data using the pandas library and then I use the `df.dropna(subset=["frame", "angle_deg"])`to drop rows that either of the columnc is missing data and then use `df = df.sort_values("frame").reset_index(drop=True)` to sort them based on frame index. I need this if the frames are out of order or if a row is removed. For the given dataset these two rows are not a neccesity but they are good to have if we would work with a "worse" dataset in the future. 

Then create a new time column for the output file called `time_s` that represents the elapsed time. `df["frame"]` selects the frame number coloumn while `df["frame"].iloc[0]` gets the first frame number, so subtraction between them gets us the first measurement at start time 0 seconds and the multiplication with `DT` converts the frame difference into seconds. This however assumes the difference in frame numbers corresponds to that many sampling intervals. For example, frames 10 and 12 are 80 ms apart with a `DT`value of 40. 

Then I convert the degrees to radians since they will be easier to work with since numpy functions like `np.sin`, `np.cos`, `np.unwrap` all expect radians. 


The to avoid angular discontinuity I use `df["angle_unwrapped"] = np.unwrap(df["angle_rad"])`. The issue of angular discontinuity is that angles are periodic while angular moment is continious. So what happens is that we get artificial jumps when calculating between measurements. `np.unwrap` solves this by detecting these discontinuities and adds or subtract a multiple of `2π`: 
| Original angle | Unwrapped angle |
|---------------:|----------------:|
| 350°           | 350°            |
| 355°           | 355°            |
| 359°           | 359°            |
| 2°             | 362°            |
| 5°             | 365°            |
| 10°            | 370°            |


A issue worth mentioning with unwrapping is that if it can't distinguish true wrapping from a genuine rapid motion since it assumes that consecutive rotations differ by less than π (180°). If the roation thus is larger than π between the measured frames then the wrapping can intrepret the measurement incorrectly. 


The relative angle `df["angle_relative"]`, is obtained by using the initial angle as a zero reference and making every subsequent angle expressed relative to it. That is why subtracting the current unwrapped angle with the initial angle gives the relative angle. 


Calculating the angular velocity simply follow the descrete measurement formula: 
$$
\omega_i \approx \frac{\theta_{i+1} - \theta_{i-1}}{t_{i+1} - t_{i-1}}
$$
Or since I'm lazy I just use contious formula: 
$$
\omega(t) = \frac{d\theta(t)}{dt}
$$

this is since the `np.gradient` from numpy library calculates the the numerical derivative of an array. 

After we have the angular velocity we can use that to calculate the revolutions per minute (rpm) so we know how fast it is spinning using: 
$$
RPM = \frac{\omega \cdot 60}{2\pi}
$$

lastly 

```python
df["angle_sin"] = np.sin(df["angle_unwrapped"])
df["angle_cos"] = np.cos(df["angle_unwrapped"])
```
Converts the angle into a 2D circular representation since a neural network might othersie intrepret `359°` and `0°` as far apart numerically while they are only a single degree appart. 

### Result
![Task1-with-angle-wrap](/img/output1.png)

The top angle seems to be fine since we can clearly see the measured range increasing and then wrapping. The angular velocity and RPM graphs however do not look very clean due to the large negative spikes. What likely is hhappening is that The spikes near −40 rad/s and −380 RPM occur where the angle drops abruptly from ~179° to ~0° and unwrap does nmot fully correct these jumps becasue the angle range is 0–180°, not 0–360°.

Chaning the unwrap to wrap explicitly gave a much better result: 
![task-1-out2](/img/output.png)

## Task 2

For Task 2 I used the events from `dataset/dvSave-2024_11_26_11_34_19.aedat4` and cropped a 25 × 25 pixel region around the center `(188, 118)`. This keeps the number of input neurons low while still providing event information close to the center of the spinning wheel. The crop preview was used to verify that the area contained enough events and that the center was placed correctly.

The event timestamps were converted into seconds relative to the first cropped event and the events were divided into time bins of 5 ms. Each bin was represented as a two-channel event frame:

```python
event_bins = np.zeros(
    (num_bins, 2, CROP_HEIGHT, CROP_WIDTH),
    dtype=np.float32,
)
```

One channel stores positive events and the other stores negative events. Each bin was normalized by its maximum count so that bins with many events do not automatically have a larger scale than bins with few events.

The ground-truth labels from Task 1 were then aligned with the event bins using `time_s` instead of stretching the label sequence to match the recording duration. Only the overlap between the event timestamps and the ground-truth timestamps was used. Because the wheel angle is a line angle and repeats every 180°, the target angle was represented with a 360° unit vector:

```python
target_sin = np.sin(2 * target_angles_rad)
target_cos = np.cos(2 * target_angles_rad)
```

This gives the network a continuous circular representation and prevents the model from treating angles at 179° and 0° as two unrelated values. I used 12 consecutive event bins as one sequence. The SNN therefore has time to accumulate events before producing an angle estimate.

The network has an input linear layer that maps the 25 × 25 event frame to 128 features, a leaky integrate-and-fire layer, and a two-neuron readout layer:

```python
class AngleSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(2 * CROP_HEIGHT * CROP_WIDTH, 128)
        self.lif = snn.Leaky(beta=0.9, spike_grad=surrogate.fast_sigmoid())
        self.readout = nn.Linear(128, 2)
```

The two readout values were interpreted as `[sin(2θ), cos(2θ)]` and converted back to degrees with `atan2` at prediction time. The loss also uses the circular representation and is calculated from the difference between the predicted and target unit vectors.

The 688 available time bins were split chronologically into 80% training data and 20% validation data. A chronological split is preferable here because the samples are time-series samples and a random split could place almost identical neighboring samples in both sets. I used AdamW with learning rate `3e-4`, a learning-rate scheduler, and early stopping with a patience of 10 epochs. Training was stopped after 41 epochs.

### Result

![Task 2 crop preview](/img/center-188-118.png)

The crop preview shows the 25 × 25 region in the center of the wheel. The crop is small but still receives clear event patterns from the rotating wheel.

![Task 2 training and validation loss](/img/task2_training_validation_loss.png)

The training loss decreases quickly and remains low. The validation loss fluctuates more, which is expected for this relatively small dataset and small crop, but the early-stopping result restores the best validation weights.

![Task 2 angle estimation](/img/task2_angle_estimate.png)

The validation prediction follows the ground-truth trend in the recording, but the estimate is less stable and biased below the ground truth for much of the validation interval. The validation RMS error was:

```text
Validation RMS error: 18.99 degrees
```

An RMS error of about 19° can still capture the general direction and motion of the wheel, but it is not very accurate for a precise angle estimate. The result could likely be improved by using a larger crop, a longer sequence length, more recordings for training, a larger network, or tuning the bin duration and learning rate. It could also be improved by training on several recordings instead of one recording.