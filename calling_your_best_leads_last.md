# Your Best Sales Leads Are the Ones You Call Last

## The conversion model every sales team builds captured 19 percent of the value a perfect call list would. Ranking by expected value captured 56 percent.

Every sales team with more leads than it can call builds the same model. Train a classifier to predict the probability a lead converts, sort the queue by that probability, and work the most likely leads first. The textbooks describe it and the CRM vendors ship it. **Ranking by conversion probability is the wrong objective, and the classifier is not the reason.**

The scarce resource on a sales floor is not leads, it is the hours to work them. The goal is not to convert the most leads, it is to book the most value with the calls you can make. Those two goals agree only when every lead is worth the same, which never happens. A small business that signs next week on one email is worth a fraction of an enterprise account that closes after three meetings, and a probability-ranked queue puts the small, cheap win on top every time.

So I built the funnel from scratch on a 2-core laptop, no GPU and no outside data. It runs Prospect to Contact to Conversion to Customer to Sales, and for every lead I draw two hidden truths: its real probability of converting (its propensity) and its real lifetime value. Because I set them, I can score any model against a perfect list that already knows every lead's true value, the oracle. Every number here comes from a notebook in the repository.

![05_captured_vs_capacity.png](outputs/figures/05_captured_vs_capacity.png)

That chart is the result. Six ways to order the call list, graded on the value they capture as the weekly capacity grows. The dashed oracle cannot be beaten. Expected value runs just under it. Conversion probability, the method almost everyone uses, sits at the bottom next to random.

## A funnel where I know the truth

Twenty thousand prospects walk the funnel. Each draws firmographics (industry, company size, region), a job title and an acquisition source, and those attributes set the two truths. **Ease and value are misaligned on purpose: the leads that are easy to close are usually cheap, and the ones worth a fortune are usually hard.** Company size pushes value up and conversion down, so across the book the two truths have a rank correlation (how well two orderings agree, from -1 to 1) near -0.36.

![01_truth_misalignment.png](outputs/figures/01_truth_misalignment.png)

Each dot is a lead; the red line traces median value against propensity, and it slopes down. Rank by the horizontal axis and you sort against the vertical one.

Value is also heavy-tailed, meaning a few accounts are worth far more than the rest. Median lifetime value is about 8,900 dollars, the top one percent sit near 139,000, and the biggest account is worth more than half a million. The top tenth of accounts holds 45 percent of the value, and the top fifth holds 63 percent.

![04_value_concentration.png](outputs/figures/04_value_concentration.png)

When a few accounts hold most of the money, which few you call decides the result.

## Two problems hide in the data

Before any model, the funnel carries two problems that real funnels have.

![02_traps.png](outputs/figures/02_traps.png)

The first is selection. A BANT gate (budget, authority, need, timeline) qualifies some leads and rejects the rest, and rejected leads are never worked, so they never get an outcome. The labels you train on exist only for the leads someone chose to pursue. Here the pursued leads average a true propensity of 0.35 against 0.25 for the rejected ones, so training on them alone overstates how often leads convert.

The second is contact. Among worked leads, the number of calls, emails and visits rises with how promising a lead looked, from about five touches for the least promising tenth to nearly eight for the most. Contact is not a neutral feature. It is effort handed out by apparent promise, so "more calls predict conversion" mixes the effect of the effort with the kind of lead that earned it.

## The model everyone builds, done well

I train a gradient-boosted classifier (a standard ensemble of decision trees) on the pursued leads and calibrate it, because a probability that gets multiplied by a dollar figure has to mean what it says. When it says 40 percent, about 40 percent convert (Brier score 0.22, calibration error 0.02), and it recovers the ranking of the hidden propensity at a rank correlation of 0.61. This is an honest model, not a strawman.

Its value sibling is a two-part model: will the lead convert, and if so for how much, fitted on the sales history. It recovers the ranking of true value at a rank correlation of 0.79. Put the halves together and you get the score the project is about.

```
expected_value = probability of converting
               x value if it converts
               x margin
               - cost to contact
```

**Rank by expected value: probability times value times margin, minus the cost to contact.** It turns into probability ranking only when value and cost are the same for every lead, which they are not.

## Who to call first

Give the team a weekly capacity, say the top five percent of the queue, let each policy pick the leads it would work, and score it by the real value of those leads against the oracle.

![05_policy_bar.png](outputs/figures/05_policy_bar.png)

Expected value captures 56 percent of the oracle. Probability captures 19 percent, barely ahead of the 18 percent from calling at random, and the BANT rule lands at 41 percent. **Sorting by the value you expect to capture, rather than the probability of a yes, books nearly three times the revenue from the same number of calls.** Ranking by predicted value alone does almost as well here, because value dominates this funnel; expected value is the safer rule because it also prices in the conversion odds and the call cost.

![05_reshuffle.png](outputs/figures/05_reshuffle.png)

The reason shows in which leads each method ranks first. Red is the probability model's top tenth: high odds, low value, down in the corner. Blue is the expected-value top tenth: real money at moderate odds. The lists barely overlap, and 97 percent of the probability top tenth is not in the value top tenth. The classifier is working perfectly; it finds the easy yeses, and the easy yeses are small.

![05_value_gains.png](outputs/figures/05_value_gains.png)

A value-gains curve says the same across the whole queue. Expected value bends up early because it front-loads the heavy accounts. **For most of the queue, ranking by probability captures no more value than calling at random**, because it sorts against value instead of ignoring it.

## Contact is a treatment, not a feature

The contact problem from earlier is where careful work still goes wrong.

![06_confounding.png](outputs/figures/06_confounding.png)

The red line groups pursued leads by how many times they were contacted and plots the conversion rate. It climbs from 36 percent in the least-contacted quarter to 45 percent in the most, and the easy read is "calling more works." The coloured lines split the same leads by apparent promise first. At any fixed amount of contact the high-promise line sits above the low-promise one, and that gap is most of the climb. Some of the slope is the calls working; much of it is that promising leads got both the calls and the conversions. Treat contact as an ordinary feature and the model credits the effort for business the lead would have done anyway.

## Value is a range, not a number

A conversion is a coin flip and a lifetime value is a draw from a long tail, so a single predicted number hides most of what you do not know. Fit the value model at the tenth and ninetieth percentiles instead of the average and you get a range.

![06_ltv_uncertainty.png](outputs/figures/06_ltv_uncertainty.png)

The band is the predicted tenth-to-ninetieth range for a sample of converted leads, sorted by the middle estimate, with the true value in red. It covers the truth 97 percent of the time, a little wide of the 80 percent it aims for. A range lets you tell a confident large account from an uncertain one with the same point estimate.

## When probability ranking is fine

The rule is not "never rank by probability." It is "rank by expected value," which becomes probability ranking the moment value stops varying.

![06_when_prob_ok.png](outputs/figures/06_when_prob_ok.png)

Hold the leads fixed and dial up the spread of lifetime value. Where every lead is worth the same, the two rankings are identical and the ratio is one. As value spreads out the value-aware list pulls ahead, and at a realistic business-to-business spread it captures more than twice as much. If your leads really are worth about the same, probability ranking is correct. Teams just reach for it by default, without checking that condition.

## What I would take away

- The scarce resource is capacity, so the objective is value captured under a limit, not conversions.
- A probability model answers "who is most likely to say yes." A call list answers "who do I work first." Using the first as the second leaves money on the table.
- Rank by expected value, which collapses to probability ranking only when value is constant.
- Calibrate the probability, since you multiply it by a dollar figure, and carry value as a range.
- Contact is effort handed out by promise, and rejected leads are missing from your labels. Both flatter a naive model.

The three-times figure belongs to this funnel, since I set the tail and the misalignment that produce it, so take it as an illustration. The mechanism, that a value-weighted objective beats a probability one under a capacity limit whenever value varies, holds regardless of the exact numbers.

Code, notebooks and the Streamlit app (make the repo public before sharing):
https://github.com/Dima806/lead_scoring_arena

Contact as a treatment, not a feature:
https://github.com/Dima806/causal_ml_101

Honest uncertainty ranges:
https://github.com/Dima806/prediction_intervals_arena

The retention side of the same value problem:
https://github.com/Dima806/market_basket_arena

Why a ranking metric is not the objective:
https://github.com/Dima806/metrics_101

Tags: Data Science, Machine Learning, Lead Scoring, Sales, Customer Lifetime Value

## References

1. Gupta, Lehmann and Stuart, Valuing Customers (2004), Journal of Marketing Research
2. Verbeke and colleagues, Profit-driven churn prediction (2012), European Journal of Operational Research
3. Elkan, The Foundations of Cost-Sensitive Learning (2001), IJCAI
4. Niculescu-Mizil and Caruana, Predicting Good Probabilities with Supervised Learning (2005), ICML
