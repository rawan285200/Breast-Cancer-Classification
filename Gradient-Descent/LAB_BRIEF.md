# Lecture 05: Gradient Descent from Scratch: Exercises

## Start here

Three photos show a car at 1, 3 and 5 metres after 1, 2 and 3 seconds. You can see the pattern. In this lab you write the loop that lets a computer find it with no one looking. Then you change two parts of the same loop and predict whether a student passes an exam.

**Time:** about 60 minutes for the four checkpoints.

**What you need:** `code/lab.py` from the download. It holds the data and a marked place for each checkpoint.

**The data:**

| The car | | | | The exam | |
|---|---|---|---|---|---|
| Time $t$ (seconds) | 1 | 2 | 3 | Hours studied $x$ | 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4 |
| Position $y$ (metres) | 1 | 3 | 5 | Passed $y$ (1 = yes, 0 = no) | 0, 0, 0, 1, 0, 1, 1, 1 |

**How to work:** write one checkpoint, run the file, and compare your number with the expected one. Go on only when they match.

### Warm-up: the smallest version

Run this first. It uses other data, the points (1, 2) and (2, 4), and a model with only one parameter: prediction = $w \times x$.

```python
import numpy as np
x, y = np.array([1., 2.]), np.array([2., 4.])
w = 0.0
for step in range(2):
    error = w * x - y
    loss = np.mean(error ** 2)
    slope = 2 * np.mean(error * x)
    print(step, round(w, 3), round(loss, 3))
    w = w - 0.05 * slope
```

Before you run it, work out the first loss (10) and the first new $w$ (0.5) by hand. The car needs one more parameter, so you will update two numbers instead of one.

### 1. Measure one prediction

**Goal:** turn "how wrong is the model?" into one number.

The model is a line:

$$\hat{y} = b + w\,t$$

$\hat{y}$ ("y hat") is the predicted position. $b$ is the start: where the car is at time 0. $w$ is its speed. $t$ is the time.

The loss is the average squared error:

$$L = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2$$

$\hat{y}_i - y_i$ is the error on photo $i$: prediction minus real position. $n$ is the number of photos, here 3. $\sum$ means add them all.

1. Set `b = 0.0` and `w = 0.0`. This model says the car never moves.
2. Compute the three predictions, then the three errors.
3. Square the errors and take their average.
4. Do the same on paper and compare.

**Check your work**

- **Expect:** errors −1, −3, −5 and a loss of 35/3, about **11.67**.
- **If it looks wrong:** 35 means you added the squares but did not divide by 3. Errors of +1, +3, +5 mean you subtracted the wrong way round.
- **Save for your report:** the loss, and one line of your paper check.
- **Help:** [notes, section 1](https://learn.aothman.org/lectures/05-gradient-descent/notes.html)

### 2. Make one update

**Goal:** move $b$ and $w$ once, in the direction that makes the loss smaller.

Each parameter has its own slope. The slope says how the loss changes when that parameter grows:

$$\text{slope}_b = \frac{2}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i) \qquad \text{slope}_w = \frac{2}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)\,t_i$$

$t_i$ is the time of photo $i$. In words: twice the average error, and twice the average of error times time.

Then step against the slope:

$$b \leftarrow b - \eta\,\text{slope}_b \qquad w \leftarrow w - \eta\,\text{slope}_w$$

$\eta$ ("eta") is the learning rate, the size of the step. The arrow means "replace the old value by".

1. Compute both slopes from the errors of checkpoint 1.
2. Update $b$ and $w$ with a learning rate of 0.05. Use the old values for both updates.
3. Compute the loss again with the new $b$ and $w$.

**Check your work**

- **Expect:** slopes **−6** and **−14.67**, then $b$ = **0.3** and $w$ = **0.733**. The loss falls from 11.67 to **2.59**.
- **If it looks wrong:** if the loss went up, you added the slope instead of subtracting it.
- **Save for your report:** $b$, $w$ and the loss before and after, and why both parameters went up.
- **Help:** [notes, section 1](https://learn.aothman.org/lectures/05-gradient-descent/notes.html)

### 3. Repeat and inspect

**Goal:** let the loop find the car's line, and learn to read a loss curve.

The loop repeats four moves: **predict → measure → find the slopes → step**, then back to predict. In plain words:

```text
start with b = 0 and w = 0
repeat many times:
    predict:  position guess = b + w * time
    measure:  error = guess - real position
              loss  = average of error squared      (save it)
    slopes:   slope_b = 2 * average of error
              slope_w = 2 * average of error * time
    step:     b = b - learning rate * slope_b
              w = w - learning rate * slope_w
```

This is a plan, not Python. You wrote every line of it in checkpoints 1 and 2; now put them in a loop.

1. Put checkpoint 2 in a loop of 1,000 updates. Save the loss at every step in a list.
2. Print the final $b$ and $w$, and the predicted position at 4 seconds.
3. Plot the list of losses: `plt.plot(losses)`, with step on the x axis and loss on the y axis.
4. Check your line against NumPy's direct answer: `np.polyfit(time, position, 1)` returns the slope first, then the start.
5. Start again from zero with learning rates 0.05, 0.15 and 0.2, for 20 updates each. Predict which one ends with the lowest loss before you run it.

**Check your work**

- **Expect:** $b$ = **−1**, $w$ = **2**, and **7 metres** at 4 seconds. After 20 updates the losses are about **0.22**, **0.08** and **30,745**.
- **If it looks wrong:** if $b$ and $w$ are close but not there yet, run more updates. If the loss grows with 0.05, check the minus sign.
- **Save for your report:** the plot, and one or two sentences on what happened with 0.2.
- **Help:** [notes, section 2](https://learn.aothman.org/lectures/05-gradient-descent/notes.html)

### 4. Train a pass-or-fail model

**Goal:** use the same loop for a yes/no question. Only the prediction and the loss change.

**The prediction** is now a chance between 0 and 1. Compute a score, then squeeze it with the sigmoid:

$$z = b + w\,x \qquad p = \frac{1}{1 + e^{-z}}$$

$x$ is the hours studied, $z$ is the score, and $p$ is the chance of passing. Here $e$ is the number 2.718, not an error. In NumPy: `np.exp(-z)`.

**The loss** is the log loss:

$$L = -\frac{1}{n}\sum_{i=1}^{n} \big[\,y_i \log p_i + (1 - y_i)\log(1 - p_i)\,\big]$$

$y_i$ is 1 if student $i$ passed and 0 if not. $n$ is now 8. In words: it is small when the model gave a high chance to what really happened, and large when it was sure and wrong. In NumPy, `np.log` is the right logarithm.

**The slopes** have the same shape as before, without the 2:

$$\text{slope}_b = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i) \qquad \text{slope}_w = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i)\,x_i$$

**The plan** is the same loop. Only the marked lines change:

```text
start with b = 0 and w = 0
repeat many times:
    predict:  score  = b + w * hours
              chance = sigmoid of score             <- new
    measure:  error = chance - passed
              loss  = log loss                      <- new, save it
    slopes:   slope_b = average of error            <- no 2
              slope_w = average of error * hours    <- no 2
    step:     the same as before
```

1. Start again with $b = 0$ and $w = 0$. Print the eight chances and the loss.
2. Make one update with a learning rate of 0.5.
3. Loop for 2,000 updates and plot the loss.
4. Find the number of hours where the chance is 0.5. That happens when the score is 0, so it is $-b / w$.
5. Call a chance of 0.5 or more a "pass" and count how many of the eight students the model gets right.

**Check your work**

- **Expect:** at the start, every chance is 0.5 and the loss is **0.693**. After one update, $b$ = **0**, $w$ = **0.219** and the loss is **0.635**. After training, $b$ is about **−5.77**, $w$ about **2.56**, and the chance crosses 0.5 at about **2.25 hours**.
- **If it looks wrong:** if the loss is `nan`, a chance reached exactly 0 or 1. Keep it inside with `np.clip(p, 1e-15, 1 - 1e-15)`.
- **Save for your report:** the first update, the loss curve, the crossing point in hours, and how many students the model gets right.
- **Help:** [notes, section 3](https://learn.aothman.org/lectures/05-gradient-descent/notes.html)

### Explain your results

Answer in your README, in a few sentences each, using your own numbers:

1. What does the shape of your loss curve say about the learning rate?
2. What does the crossing point mean for a student?
3. The model does not get all eight students right. Look at the data: could any single cut-off in hours do it?

**Stop here for the class submission.** Finish the four checkpoints, include what each one asks you to save, and name one limitation.

**Finished early?** Train the same pass-or-fail loop on the loan data in `data/`, or try the optional practice below. Neither is part of the class submission.


## How this lab connects

### Before this lab

- **Helpful background:** [Lab 01](https://learn.aothman.org/lectures/01-python-for-ds/exercises.html): Arrays and the least-squares line.
- **Helpful background:** [Lab 03](https://learn.aothman.org/lectures/03-math-for-ml/exercises.html): What a gradient is and how to check one.

### Next related work

- **Required:** [Lab 09](https://learn.aothman.org/lectures/09-net-in-pytorch/exercises.html): This afternoon's lab repeats prediction, loss and update in PyTorch.
- **Required:** [Day 4 assignment](https://learn.aothman.org/lectures/09-net-in-pytorch/assignment.html): The Day 4 assignment uses checkpoint 4's logistic regression on real data.

**Catching up:** Missed Day 2? Read section 2 of the Lab 03 notes (gradients). This lab supplies its own data.

[See the full lab path](https://learn.aothman.org/syllabus/lab-path.html).

## Lab

Work in `code/lab.py` or a notebook. You choose your functions. The checkpoints give you an order to try; they do not prescribe your implementation. Use the libraries named in the checkpoint.

### What to hand in

- Your script or notebook, runnable from a fresh start.
- A `README.md` in this lab’s folder (start from `REPORT_TEMPLATE.md` in the download): what you tried, the results asked for above, and one limitation. Include the plot or table requested by your checkpoints.
- `AI_USE.md`: what you asked an AI tool and what you used, or “No AI used.”

### How your work is reviewed

Your instructor checks whether your code reproduces your report, whether the comparison is fair, and whether you can explain a result. There is no target score to copy. Optional investigations are not required for a complete class submission.

### If you get stuck

Keep the last working version. Write down what you expected, what happened, and the smallest input that shows the problem. Bring those three things to your instructor. Try one hint below at a time; some hints are for optional investigations.

### Hints (open one only when you need it)

<details>
<summary>Turning a formula into NumPy</summary>

NumPy works on the whole list at once. `b + w * time` gives all three predictions. A sum divided by $n$ is `np.mean(...)`, so $\frac{2}{n}\sum (\ldots)$ is `2 * np.mean(...)`.
</details>

<details>
<summary>Updating both parameters together</summary>

Compute both slopes first, then change $b$ and $w$. If you change $b$ and then recompute the error for $w$, your numbers will not match the expected ones.
</details>

<details>
<summary>Plotting the loss</summary>

`import matplotlib.pyplot as plt`, then `plt.plot(losses)`, `plt.xlabel("step")`, `plt.ylabel("loss")` and `plt.savefig("loss.png")`. The file goes in your README.
</details>

<details>
<summary>Is it working?</summary>

Print the loss every 100 steps. It should fall quickly at first, then slowly. If it grows, the step is too large or the sign is wrong.
</details>

<details>
<summary>Optional: the loan data</summary>

Read `data/README.md` first. The target is `Risk == "bad"`. Leave `Sex` out: a model should not set prices by sex. An empty account value means "no account". Turn text columns into 0/1 columns with `pd.get_dummies`. Hold back a quarter of the rows for testing, and standardise with the mean and standard deviation of the training rows only.
</details>

### AI rule

AI may explain an error or an idea. Write the class code and explanations yourself. Record any help in `AI_USE.md`; be ready to explain a line of your work. The separate assignment states its own AI policy.

### Save and submit

From the course repository, start a branch for this lab. Before committing, stage the **whole lab folder**, including its README and AI-use note.

```bash
git switch main
git pull
git switch -c lab-05
# Work on the checkpoints, then return to the repository root.
git add 05-gradient-descent
git diff --cached --stat
git commit -m "05: record lab results"
git push -u origin lab-05
```

Open a pull request to `main`. Check that it contains only this lab’s files, then merge when your report is ready. Keep datasets and environments out unless the assignment explicitly asks for them.

### Exit ticket

In your own words: what did your result show, and what would it be wrong to conclude from it? Use the subject-specific exit questions in the slide deck as your final check.


## From a straight line to the Day 4 assignment

Turn the score into a probability before measuring the error. Try one observation with feature $x=2$, label $y=1$, weight $w=0$ and bias $b=0$.

1. The score is $z=wx+b=0$. The sigmoid gives $p=1/(1+e^{-z})=0.5$.
2. The loss is $\log(1+e^z)-yz$. At zero it is $\log 2$, about 0.693. Use `np.logaddexp(0, z) - y*z` for large scores.
3. Differentiate with respect to the score. The first term gives $e^z/(1+e^z)=p$, the second gives $-y$. Multiply by $x$ for the weight gradient, so $(p-y)x=-1$. The bias gradient is $p-y=-0.5$.
4. Subtract 0.1 times each gradient. The new weight is 0.1 and the new bias is 0.05. The score rises to 0.25 and the loss drops to about 0.576.

For several rows, average their gradients before taking the step. [Try the assignment](https://learn.aothman.org/lectures/09-net-in-pytorch/assignment.html).

## Optional practice

### P.1 Parsons problem
Put these lines in order to make gradient descent. One line is a distractor: it does not belong.

```text
def gradient_descent(grad, theta0, lr, steps):
    theta = theta0
    for _ in range(steps):
        theta = theta + lr * grad(theta)
        theta = theta - lr * grad(theta)
    return theta
```

### P.2 Half-complete example
Fill the blank so the function returns the log-loss gradient of logistic regression.

```python
def log_loss_grad(Xb, y, theta):
    p = sigmoid(Xb @ theta)
    return ______________________
```

### P.3 Blank problem (homework)
Write a function that standardises a training and a test array with the training mean and std. Predict before running: is the mean of each standardised test column exactly 0?

## Questions

### Recall
R.1 and R.2: the recall questions at the start of `notes.md`.

### 1. What does training do?
1.1 Run your `gradient_descent` on the four points of the notes' worked example for 1, 2 and 500 steps. Predict first: is the loss lower after each step?
1.2 Why does the update subtract the gradient instead of adding it?
1.3 Predict: if every $y$ is doubled, what happens to the gradient at $\theta = 0$?
1.4 Predict, then check with your trained line on the car's photos: where is the car at 5 seconds? What does the model assume that the photos cannot confirm?

### 2. Is training stable?
2.1 In pipeline step 3, train for 200 steps with learning rates 0.05, 0.5, 5 and 50. Predict which ends lowest, then explain what happens at 50.
2.2 Why does multiplying one feature by 100 slow gradient descent down but not change the least-squares predictions?
2.3 Predict the behaviour at exactly $\eta = 2/\lambda_{\max}$: converge, diverge, or neither?

### 3. Do the probabilities match what happens?
3.1 Compute the log loss (your own function, or `sklearn.metrics.log_loss`) for labels $(0, 0, 1, 1)$ and three sets of probabilities: all 0.5; $(0.1, 0.2, 0.7, 0.9)$; and $(1, 0, 1, 1)$. Predict the order from smallest to largest first.
3.2 Why does `np.log(sigmoid(z))` fail for $z = -1000$?
3.3 Predict the gradient at $\theta = 0$ if the labels in the notes' one-step example are flipped to $(1, 1, 0, 0)$.

### 4. Can we read the weights? (homework, with the stretch)
4.1 With `ridge_grad`, train on diabetes for $\lambda = 0, 0.1, 1, 10$. Predict what happens to the size of the weights $\lVert w \rVert$ and to the training MSE, then check.
4.2 Why is the intercept not penalised?
4.3 Predict the training MSE and $\lVert w \rVert$ as $\lambda \to \infty$.

## Solutions

Solutions are released after the session.
