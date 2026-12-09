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