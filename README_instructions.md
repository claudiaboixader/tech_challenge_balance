# Product Engineer — take-home: a face gate for Balance OS

Hi, and thanks for taking the time. This exercise is a small, real problem from our
roadmap. There is no single right answer. We care much more about how you think, how
honestly you measure, and what you decide is worth building than about the final
accuracy number.

**Time budget:** whatever you need, but no need to gold-plate it. We'd rather see sharp
judgment on a smaller surface than an exhausted kitchen sink.

---

## Context

Balance Phone makes a phone that helps people build a healthier relationship with their
device. The software on it, Balance OS, blocks distraction, understands how someone uses
their phone, and helps keep younger users safer online. Not a dumbphone, not anti-tech:
technology that serves your life instead of hijacking it.

One of the protections in Balance OS is **explicit content detection**. While it is on,
the phone captures what is on screen up to about three times per second and runs it
through a two-stage on-device image classifier. If the classifier finds explicit content,
the phone leaves the screen and shows a block page. Everything happens on the device;
no image ever leaves the phone.

It works, but it is expensive. Most of what is on a phone screen is chats, settings,
lists, maps and text, with no person in it at all, and we still pay for the full
classifier on every frame. That costs battery and CPU on a phone people use all day.

## The idea

Put a **tiny, cheap model in front of the expensive one**: a gate. If the gate says there
is no person on screen, we skip the explicit content classifier for that frame. If it
says there might be, the frame goes through as it does today.

Our starting idea is a **face detector** as that gate. Your job is to build it, measure
it honestly, and tell us whether it is the right idea.

---

## What we'd like you to do

Roughly in order of importance:

**1. Build the gate.**
Train or fine-tune a small model that takes a phone screenshot and decides whether a
face is visible (a score or boxes, your choice). Pretrained backbones are fine. Use
any public dataset you like (WIDER FACE and FDDB are common starting points).

It has to fit on a phone:
- model file **under 2 MB**;
- **under 30 ms per frame** on a mid-range Android CPU, single thread. You don't need a
  phone: measure on your laptop CPU and explain how you'd translate that to a phone;
- exportable to a format that runs on Android (TFLite or ONNX).

**2. Compare it with an off-the-shelf detector.**
Run one existing face detector as a baseline. Does training your own earn its keep?
"The off-the-shelf one is better, use that" is an acceptable answer if you argue it.

**3. Measure it where it will actually run.**
Public face datasets are photos. The gate will see phone screenshots. Build a small
evaluation set of screenshots (around 100 to 200 is enough) and report how the gate
does there, not only on the dataset's test split. Choose an operating point
(threshold) and tell us why you picked it. Think about which mistake costs more here.

**4. Is a face detector the right gate?**
Step back from the model. Given what the gate is for, is "is there a face?" the right
question to ask? What would you change, and what would you keep?

**5. Product memo, one page.**
Suppose Balance OS ships an on-device face detector. Where else could the product use
it to help people? Where should it *not* be used, even if it technically could be? Be
concrete, and tell us which of your ideas you would build first.

You don't have to finish everything. A thoughtful, working slice of 1 to 3 plus a good
answer to 4 and 5 is a strong submission.

---

## Rules that are not negotiable

- **No explicit images, ever.** Do not search for, collect or use explicit or sexual
  imagery for this exercise, in your data or your evaluation. You do not need it to
  answer any of the questions above. If you think you would, write down how you'd
  approach it instead.
- **Your screenshot set:** use your own phone or public content. Don't include other
  people's private messages or photos of people who haven't agreed to it.
- **Note the licence** of every dataset and pretrained model you use.

---

## Format — your call

Deliver it in whatever form best shows your work: a repository, a notebook, or both. Use
AI tools if that's how you work (we do). We always read:

- a short **README**: how to run it, what you built, the **decisions you made and why**,
  what you left out, what you'd do next;
- your **numbers**: size, speed, and accuracy on both the public set and your screenshot
  set, with the operating point you chose;
- the **product memo** (step 5).

Please also send the model file.

## What we're looking at

- **ML and research:** sensible model choices under real constraints; you know why your
  model behaves as it does.
- **Honest evaluation:** you measured what matters, on data that looks like reality,
  and you say where your model fails.
- **Product judgment:** you thought about what the gate is for, and your memo separates
  what helps people from what merely could be done.
- **Engineering:** clean code that runs from the README, something we'd want to build on.
- **Communication:** you explain trade-offs crisply and know the limits of your work.

## Notes

- Questions are welcome. Knowing what to ask is part of the job.
- We'll go through your submission together in a call of about an hour.

Have fun with it.
