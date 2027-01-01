# Lecture 09: The Network in PyTorch: Exercises

## Start here

**Objective:** build a program that reads a handwritten digit it has never seen, and prove how well it reads.

A bank could use a reader like this for the numbers on cheques. Before anyone trusts it, they will ask two questions: *how often is it right on new digits?* and *how did you choose this version?* At the end of this lab you can answer both with your own numbers.

**You are finished when you have:**

1. a trained network that reads about 96 of every 100 new digits correctly,
2. a plot that shows which epoch you kept, and why,
3. one digit it misread, with your explanation.

**The path:** each checkpoint gives you one piece of the objective.

| Checkpoint | What you build | Why the objective needs it |
|---|---|---|
| 1. Prepare | three groups of digits | "digits it has never seen" must be kept apart from the start |
| 2. Train | a network and one epoch | this is the reader |
| 3. Keep the best | the full loop and the plot | this is how you choose the version |
| 4. Test | one score and one mistake | this is the proof |

**Time:** about 60 minutes: 10, 20, 20 and 10.

**What you need:** `code/lab.py` from the download, with a marked place for each checkpoint. Install the packages first: `pip install -r requirements.txt`. The digits come with scikit-learn.

**This is the Day 4 afternoon lab.** It follows this morning's [Lab 05](https://learn.aothman.org/lectures/05-gradient-descent/exercises.html). Labs 07 and 08 are optional extra practice.

**How to work:** write one checkpoint, run the file, and compare your numbers with the expected ones. Go on only when they are close. The plans below are in plain words, not Python: turning them into code is your job.

**Stuck?** Try in this order: read "If it looks wrong", open one hint, ask the person next to you, ask your instructor. If you still use an AI tool, ask it to explain the error, not to write the checkpoint.

### PyTorch words you need

You saw most of these on the slides. Come back to this table while you work.

| In PyTorch | What it does |
|---|---|
| `torch.tensor(a, dtype=torch.float32)` | turns a NumPy array into a PyTorch array. Use `float32` for pixels |
| `torch.tensor(a, dtype=torch.int64)` | the same, for labels, which must be whole numbers |
| `nn.Sequential(...)` | runs layers one after the other |
| `nn.Linear(64, 32)` | a weighted sum: 64 numbers in, 32 out |
| `nn.ReLU()` | negative numbers become 0 |
| `nn.CrossEntropyLoss()` | softmax and minus log together, so give it raw scores |
| `torch.optim.Adam(model.parameters(), lr=0.001)` | takes the update step for every parameter |
| `DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)` | hands you 32 digits and their labels at a time |
| `with torch.no_grad():` | "only measure, do not learn". Use it for validation and test |
| `loss.item()` | the loss as a plain Python number |

### 1. Prepare the digits

**Goal:** three separate groups of digits, with pixels between 0 and 1.

Each digit is a photo of 8 by 8 pixels, stored as 64 numbers from 0 (white) to 16 (black).

1. Look at one digit: `plt.imshow(X[0].reshape(8, 8), cmap="gray_r")`. Print its label, `y[0]`.
2. Divide all pixels by 16.
3. Split with `train_test_split`, as on Day 3, in two steps. First keep 20% for **test**. Then split the rest: 25% of it for **validation**, and what is left for **training**. Use `stratify` and `random_state=0` both times.
4. Turn the six arrays into PyTorch tensors with the first two rows of the table.

**Check your work**

- **Expect:** the first digit is a **0**. The groups have **1,077** training, **360** validation and **360** test digits. The smallest pixel is 0 and the largest is 1.
- **If it looks wrong:** a largest pixel of 16 means you did not divide. If validation has 288 digits, you took 20% of the rest, not 25%.
- **Save for your report:** the three sizes, and one sentence on what each group is for.
- **Help:** [notes, section 2](https://learn.aothman.org/lectures/09-net-in-pytorch/notes.html)

### 2. Train a small network

**Goal:** a network that learns something in one epoch. An epoch is one pass over all the training digits.

**The network** has 64 inputs, 32 hidden units and 10 scores, as on slide 10. Start with `torch.manual_seed(0)`, so that you get the same numbers each time you run it.

**Before training**, measure the loss on the training digits. The network is guessing, so each digit gets a chance of about 1 in 10. The loss for one digit is minus the log of the chance given to the true digit:

$$\text{loss} = -\log p_{\text{true}} \qquad -\log 0.1 = 2.30$$

$p_{\text{true}}$ is the chance the network gives to the true digit, and $\log$ is the natural logarithm. So expect a loss near 2.30.

**The plan for one epoch:**

```text
for each batch of 32 digits and their labels:
    clear:    empty the old gradients
    predict:  scores = model(digits)
    measure:  loss = loss function(scores, labels)
    slopes:   go backward from the loss
    step:     let the optimizer update the parameters
    save the loss of this batch
print the average of the saved losses
```

These are the five lines of slide 12, inside a loop over the batches.

1. Build the model, the loss function, the optimizer and the loader.
2. Print the loss before training.
3. Write the plan above for **one** epoch and print the average loss.
4. Put it in a loop of 10 epochs. Print the average loss of each epoch.

**Check your work**

- **Expect:** about **2.3** before training, about **2.2** to **2.3** for epoch 1, and about **0.5** for epoch 10. There are 34 batches in an epoch.
- **If it looks wrong:** if the loss stays near 2.3 for all 10 epochs, check that `optimizer.step()` runs and that you call `backward()` on the loss. If it is still above 1.5 at epoch 10, check that there is no softmax in your model. If it falls and then rises again, check that you clear the gradients for every batch.
- **Save for your report:** the loss before training and after epochs 1 and 10.
- **Help:** [notes, section 1](https://learn.aothman.org/lectures/09-net-in-pytorch/notes.html)

### 3. Keep the best version

**Goal:** choose the epoch with evidence, not by feeling.

If you train for too long, the network starts to memorise the training digits. You see it when the validation loss stops falling. So after each epoch you measure the validation loss, and keep a copy of the network each time it reaches a new lowest value.

**Patience** is the number of epochs you wait for a new lowest value before you stop. Use 10.

**The plan:**

```text
start again with a new model and a new optimizer
lowest = infinity,  waited = 0

for each epoch, up to 300:
    train one epoch                         <- your checkpoint 2
    measure the validation loss             <- all validation digits at once, no learning
    save both losses in two lists

    if the validation loss is lower than lowest:
        lowest = this loss
        remember this epoch
        keep a copy of the parameters
        waited = 0
    otherwise:
        waited = waited + 1
        if waited is 10: stop

put the kept copy back into the model
```

To keep a copy: `copy.deepcopy(model.state_dict())`. To put it back: `model.load_state_dict(kept_copy)`.

1. Write the plan. Print the epoch you kept, its validation loss, and the epoch where training stopped.
2. Plot both lists on one chart, with the epoch on the x axis and the loss on the y axis. Name both axes and both lines.
3. Draw a vertical line at the epoch you kept: `plt.axvline(best_epoch)`.

**Check your work**

- **Expect:** a kept epoch between about **70** and **90**, with a validation loss of about **0.13**. Training stops exactly 10 epochs later. The whole run is short: it took 2 seconds on our test machine.
- **If it looks wrong:** if training stops after a few epochs, check that `waited` goes back to 0. If the kept epoch is 300, the stop never happens.
- **Save for your report:** the plot, the epoch you kept and why.
- **Help:** [notes, section 2](https://learn.aothman.org/lectures/09-net-in-pytorch/notes.html)

### 4. Test and explain

**Goal:** the proof. How well does it read digits it has never seen?

Until now you have not used the test digits. Use them **once**, with the kept version. If you go back and change the network after seeing this score, it is no longer a fair test.

**The plan:**

```text
without learning:
    scores  = model(test digits)
    chances = softmax of the scores, along each row
answer  = the digit with the highest chance, for each row
accuracy = how often answer equals the true label
find the rows where answer and label differ
```

In PyTorch: `torch.softmax(scores, dim=1)` and `chances.argmax(dim=1)`. `dim=1` means "along each row", so once per digit.

1. Print the test accuracy and the number of misread digits.
2. Choose one misread digit. Show its picture.
3. Print its true label and its two highest chances: `chances[i].topk(2)`, where `i` is its row number.

**Check your work**

- **Expect:** an accuracy of about **0.96** to **0.97**, so between 10 and 15 misread digits out of 360.
- **If it looks wrong:** near 0.10 means the model is guessing: you are testing a new, untrained model. Load the kept copy into the model first. If it is close to 1, check that you are testing the test digits and not the training digits.
- **Save for your report:** the accuracy, the picture, its true label and the two highest chances.
- **Help:** [notes, section 2](https://learn.aothman.org/lectures/09-net-in-pytorch/notes.html)

### Explain your results

Answer in your README, in a few sentences each, using your own numbers. These answers are the objective of the lab:

1. **How well does it read new digits?** Give the test accuracy. Then measure the accuracy on the training digits too. Which one is higher, and which one answers the bank?
2. **How did you choose this version?** Point to your plot. Why not the last epoch?
3. **What does it get wrong?** Describe your misread digit. Was the network sure or unsure?
4. **Would you trust it with a cheque?** An amount with 5 digits needs all 5 to be right. If each digit is right 96% of the time and the mistakes are independent, that is $0.96^5 \approx 0.82$. What does that mean for the bank?

**Stop here for the class submission.** Finish the four checkpoints, include what each one asks you to save, and name one limitation. If your numbers are a little different from the expected ones, report yours.

**Finished early?** Change one thing, such as 64 hidden units, and repeat checkpoint 3. Compare the **validation** losses. Do not use the test digits to choose.


## How this lab connects

### Before this lab

- **Required:** [Lab 05](https://learn.aothman.org/lectures/05-gradient-descent/exercises.html): The prediction, loss and update loop from this morning.
- **Helpful background:** [Lab 07](https://learn.aothman.org/lectures/07-neural-net-numpy/exercises.html): Optional: the network in NumPy.
- **Helpful background:** [Lab 08](https://learn.aothman.org/lectures/08-pytorch-bridge/exercises.html): Optional: PyTorch's pieces one at a time.

### Next related work

- **Required:** [Day 4 assignment](https://learn.aothman.org/lectures/09-net-in-pytorch/assignment.html): The Day 4 assignment: logistic regression with your own gradient descent.
- **Helpful background:** [Lab 11](https://learn.aothman.org/lectures/11-sentiment/exercises.html): Keep held-out evaluation when the inputs become text.

**Catching up:** Missed the morning? Do Lab 05 checkpoints 1 to 3 first (about 30 minutes). This lab loads its own data.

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
<summary>Three parts, not two</summary>

You need training data, validation data to decide when to stop, and test data for the final number. Something like 60/20/20, stratified.
</details>

<details>
<summary>Pixels</summary>

The pixel values run from 0 to 16. Dividing by 16 puts them between 0 and 1.
</details>

<details>
<summary>A small network</summary>

64 inputs, one hidden layer with ReLU, 10 outputs is enough. `nn.CrossEntropyLoss` takes the raw outputs (no softmax before it).
</details>

<details>
<summary>One epoch</summary>

For each batch: zero the gradients, forward, loss, backward, step. Adam with a learning rate around 0.001 and batches of 32 work well.
</details>

<details>
<summary>Early stopping</summary>

After each epoch, measure the validation loss with `model.eval()` and `torch.no_grad()`. Keep a copy of the best weights with `copy.deepcopy(model.state_dict())`, and stop after some epochs without improvement (your patience; 10 is a good start).
</details>

<details>
<summary>How sure is the model?</summary>

`torch.softmax(outputs, dim=1).max(dim=1)` gives the highest probability and the digit it belongs to.
</details>

### AI rule

AI may explain an error or an idea. Write the class code and explanations yourself. Record any help in `AI_USE.md`; be ready to explain a line of your work. The separate assignment states its own AI policy.

### Save and submit

From the course repository, start a branch for this lab. Before committing, stage the **whole lab folder**, including its README and AI-use note.

```bash
git switch main
git pull
git switch -c lab-09
# Work on the checkpoints, then return to the repository root.
git add 09-net-in-pytorch
git diff --cached --stat
git commit -m "09: record lab results"
git push -u origin lab-09
```

Open a pull request to `main`. Check that it contains only this lab’s files, then merge when your report is ready. Keep datasets and environments out unless the assignment explicitly asks for them.

### Exit ticket

In your own words: what did your result show, and what would it be wrong to conclude from it? Use the subject-specific exit questions in the slide deck as your final check.


## Assignment: train a classifier with your own gradient descent
The Day 4 assignment has its own page, with the starter code and report template in one download (the data ship with scikit-learn): [Assignment](https://learn.aothman.org/lectures/09-net-in-pytorch/assignment.html).

## Optional practice

### P.1 Parsons problem (novices start here)
Order these lines into the early-stopping check at the end of an epoch (`best` starts at `inf`, `waited` at 0). One line is a distractor.

```text
if val_loss < best:
    best, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
    best, best_state, waited = val_loss, model.state_dict(), 0
else:
    waited += 1
```

### P.2 Half-complete example
Fill the blank so the function returns the accuracy from logits. Hints: `model(X)` has shape `(n, 10)`; `.argmax(dim=1)` returns, for each row, the column index of the largest value (shape `(n,)`); comparing with `y` gives booleans; `.float().mean()` turns them into 1.0/0.0 and averages; `.item()` extracts a Python number.

```python
def evaluate_accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return ______________________.float().mean().item()
```

### P.3 Blank problem
Write `softmax(z)` in NumPy for a vector `z`, stable for large values (`np.exp` overflows to `inf` above about 709). Predict `softmax([1000, 1000])` before running it.

## Questions

### Recall
R.1 to R.3: the recall questions at the start of `notes.md`.

### 1. Softmax and cross-entropy
1.1 The gradient, and why it sums to 0.
1.2 Why adding a constant to every logit changes nothing.
1.3 Loss with 10 equal logits.

### 2. Validation and early stopping
2.1 Epochs trained with minimum at $e^*$ and patience $P$.
2.2 Why not stop on the test loss.
2.3 `state_dict()` without `deepcopy`.

### 3. Optimisers
3.1 Momentum $v_3$ and its limit.
3.2 Adam's first step size.
3.3 Plain SGD with $\eta = 0.1$.

### 4. Regularisation
4.1 The penalty behind weight decay.
4.2 Why dropout is off during validation.
4.3 Variance of a dropped-out activation.

## Solutions

Solutions are released after the session.
