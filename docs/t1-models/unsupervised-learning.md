# Unsupervised Learning

<span class="badge badge--time">35 min</span>
<span class="badge badge--level">Classic models</span>
<span class="badge">Needs: Classification</span>

Everything in this group so far has needed a column containing the answer. This
page is about what you can do when nobody gave you one, and about why that is
harder than it first sounds.

## Why this matters

Somebody had to decide that those customers churned and write it down. Somebody
had to label those images. That person is the expensive part of machine
learning, and most of the data in the world has never had one.

So the common situation is not the churn file. It is a table that arrived from a
system, with rows and columns and no answer anywhere, and a question that sounds
like "what is going on in here".

There is a second reason this page exists. The methods are easy to run and easy
to believe, and they will hand you a confident, colourful, completely meaningless
result without any warning that they have done so. Knowing when not to trust
them is most of the skill.

## What changes when the answer column is missing

<svg viewBox="0 0 680 290" role="img" aria-labelledby="u1-title u1-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="u1-title">The same table with and without an answer column</title>
<desc id="u1-desc">With a target column you can learn a mapping and score it against held back answers. Without one there is nothing to score against, so the question changes from predict this to what is in here.</desc>
<text x="170" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">supervised</text>
<text x="510" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="var(--h-cherry)">unsupervised</text>
<rect x="20" y="36" width="64" height="28" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="52" y="50" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">age</text>
<rect x="84" y="36" width="84" height="28" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="126" y="50" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">income</text>
<rect x="168" y="36" width="64" height="28" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="200" y="50" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">visits</text>
<rect x="232" y="36" width="78" height="28" fill="var(--h-cherry)" stroke="var(--h-cherry)"/>
<text x="271" y="50" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">churn</text>
<rect x="20" y="64" width="64" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="52" y="77" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">34</text>
<rect x="84" y="64" width="84" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="126" y="77" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">41200</text>
<rect x="168" y="64" width="64" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="200" y="77" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">12</text>
<rect x="232" y="64" width="78" height="26" fill="var(--h-cherry-wash)" stroke="var(--h-cherry-line)"/>
<text x="271" y="77" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">Yes</text>
<rect x="20" y="90" width="64" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="52" y="103" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">28</text>
<rect x="84" y="90" width="84" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="126" y="103" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">33800</text>
<rect x="168" y="90" width="64" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="200" y="103" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">5</text>
<rect x="232" y="90" width="78" height="26" fill="var(--h-cherry-wash)" stroke="var(--h-cherry-line)"/>
<text x="271" y="103" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">No</text>
<rect x="20" y="116" width="64" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="52" y="129" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">51</text>
<rect x="84" y="116" width="84" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="126" y="129" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">67500</text>
<rect x="168" y="116" width="64" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="200" y="129" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">22</text>
<rect x="232" y="116" width="78" height="26" fill="var(--h-cherry-wash)" stroke="var(--h-cherry-line)"/>
<text x="271" y="129" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">No</text>
<rect x="20" y="142" width="64" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="52" y="155" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">43</text>
<rect x="84" y="142" width="84" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="126" y="155" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">52000</text>
<rect x="168" y="142" width="64" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="200" y="155" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="400" fill="var(--h-graphite)">9</text>
<rect x="232" y="142" width="78" height="26" fill="var(--h-cherry-wash)" stroke="var(--h-cherry-line)"/>
<text x="271" y="155" dy="0.36em" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">Yes</text>
<rect x="360" y="36" width="74" height="28" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="397" y="50" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">age</text>
<rect x="434" y="36" width="94" height="28" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="481" y="50" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">income</text>
<rect x="528" y="36" width="74" height="28" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="565" y="50" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="var(--md-default-fg-color)">visits</text>
<rect x="360" y="64" width="74" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="397" y="77" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">34</text>
<rect x="434" y="64" width="94" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="481" y="77" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">41200</text>
<rect x="528" y="64" width="74" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="565" y="77" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">12</text>
<rect x="360" y="90" width="74" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="397" y="103" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">28</text>
<rect x="434" y="90" width="94" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="481" y="103" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">33800</text>
<rect x="528" y="90" width="74" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="565" y="103" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">5</text>
<rect x="360" y="116" width="74" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="397" y="129" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">51</text>
<rect x="434" y="116" width="94" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="481" y="129" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">67500</text>
<rect x="528" y="116" width="74" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="565" y="129" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">22</text>
<rect x="360" y="142" width="74" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="397" y="155" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">43</text>
<rect x="434" y="142" width="94" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="481" y="155" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">52000</text>
<rect x="528" y="142" width="74" height="26" fill="var(--md-default-bg-color)" stroke="var(--h-surface-line)"/>
<text x="565" y="155" dy="0.36em" text-anchor="middle" font-size="10.5" fill="var(--h-graphite)">9</text>
<rect x="608" y="36" width="56" height="132" rx="6" fill="none" stroke="var(--h-cherry)" stroke-width="2" stroke-dasharray="5 4"/>
<text x="636" y="94" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">no</text>
<text x="636" y="110" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">answer</text>
<text x="636" y="126" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">column</text>
<line x1="20" y1="192" x2="296" y2="192" stroke="var(--h-surface-line)"/>
<line x1="360" y1="192" x2="664" y2="192" stroke="var(--h-surface-line)"/>
<text x="20" y="214" font-size="12" font-weight="700" fill="var(--md-default-fg-color)">you can ask: will this one churn?</text>
<text x="20" y="234" font-size="11" fill="var(--h-graphite)">hold some rows back, predict them,</text>
<text x="20" y="250" font-size="11" fill="var(--h-graphite)">compare with the truth, get a score</text>
<text x="360" y="214" font-size="12" font-weight="700" fill="var(--h-cherry)">you can ask: what kinds of customer are in here?</text>
<text x="360" y="234" font-size="11" fill="var(--h-graphite)">hold some rows back, and compare them with what?</text>
<text x="360" y="250" font-size="11" fill="var(--h-graphite)">there is nothing on the other side of the comparison</text>
<text x="340" y="280" text-anchor="middle" font-size="12" fill="var(--h-graphite)">One missing column removes the question, the metric and the safety net all at once.</text>
</svg>

Three things change, and the third is the one people underestimate.

**The question changes.** Not "predict this" but "what structure is in here".
Those are different jobs, and the second one has no single correct answer.

**The metrics disappear.** Accuracy, precision, recall, F1, ROC AUC, the
confusion matrix. Every one of them compares a prediction against a truth, and
there is no truth. Not a hidden one, not a held-back one. None.

**Your judgment becomes load-bearing.** The algorithm produces groups. Whether
they mean anything, and what to call them, is your decision and it goes in the
report under your name.

!!! ml "ML connection"

    The Classification page called this the same map and a different continent.
    This is what that means in practice: every metric on that page needs
    `y_test`, and here there is no `y_test` to pass.

    The baseline idea does not survive the crossing either. There is no dummy
    model to beat, because there is nothing to be right or wrong about.

## Four things you can do without labels

<svg viewBox="0 0 680 310" role="img" aria-labelledby="u2-title u2-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="u2-title">Four things you can do without labels</title>
<desc id="u2-desc">Clustering finds groups of similar rows. Dimensionality reduction keeps most of the information in fewer columns. Anomaly detection finds the rows unlike the rest. Density estimation learns what typical looks like.</desc>
<rect x="5" y="14" width="327" height="126" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<text x="155" y="44" font-size="13" font-weight="700" fill="var(--h-cherry)">Clustering</text>
<text x="155" y="64" font-size="11" fill="var(--h-graphite)">which rows belong together</text>
<text x="155" y="118" font-size="10.5" font-weight="700" fill="var(--h-cherry)">the next two pages</text>
<rect x="348" y="14" width="327" height="126" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<text x="498" y="44" font-size="13" font-weight="700" fill="var(--h-cherry)">Dimensionality reduction</text>
<text x="498" y="64" font-size="11" fill="var(--h-graphite)">fewer columns, same information</text>
<text x="498" y="118" font-size="10.5" font-weight="700" fill="var(--h-cherry)">the next two pages</text>
<rect x="5" y="166" width="327" height="126" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="155" y="196" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Anomaly detection</text>
<text x="155" y="216" font-size="11" fill="var(--h-graphite)">which row is unlike the rest</text>
<rect x="348" y="166" width="327" height="126" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="498" y="196" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Density estimation</text>
<text x="498" y="216" font-size="11" fill="var(--h-graphite)">what does typical look like</text>
<circle cx="65.4" cy="78.2" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="60.9" cy="77.2" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="73.3" cy="77.7" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="79.1" cy="66.0" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="65.6" cy="67.7" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="57.9" cy="72.3" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="67.0" cy="77.8" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="69.6" cy="94.1" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="72.8" cy="59.6" r="3.2" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="101.8" cy="104.4" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="95.4" cy="121.8" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="98.0" cy="92.4" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="102.8" cy="107.4" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="89.4" cy="101.7" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="94.4" cy="109.8" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="96.2" cy="110.6" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="116.5" cy="102.8" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="92.7" cy="107.8" r="3.2" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="66.9" cy="107.6" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="69.9" cy="102.2" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="47.7" cy="113.5" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="49.2" cy="108.4" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="61.1" cy="120.5" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="58.0" cy="111.5" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="69.1" cy="117.6" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="54.9" cy="124.9" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="48.9" cy="115.5" r="3.2" fill="var(--h-graphite)" opacity="0.85"/>
<line x1="382" y1="122" x2="472" y2="62" stroke="var(--h-cherry)" stroke-width="2.5"/>
<circle cx="473.5" cy="72.9" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="473.5" y1="72.9" x2="471.8" y2="62.2" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="397.5" cy="103.3" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="397.5" y1="103.3" x2="400.2" y2="109.8" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="413.9" cy="91.0" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="413.9" y1="91.0" x2="414.0" y2="100.7" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="434.2" cy="85.6" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="434.2" y1="85.6" x2="432.3" y2="88.5" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="388.7" cy="136.9" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="388.7" y1="136.9" x2="387.5" y2="118.3" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="437.7" cy="94.9" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="437.7" y1="94.9" x2="437.4" y2="85.1" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="396.5" cy="112.2" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="396.5" y1="112.2" x2="398.0" y2="111.3" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="454.6" cy="63.5" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="454.6" y1="63.5" x2="444.8" y2="80.2" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="449.1" cy="77.4" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="449.1" y1="77.4" x2="448.1" y2="77.9" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="416.5" cy="100.6" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="416.5" y1="100.6" x2="408.0" y2="104.7" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="425.5" cy="92.0" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="425.5" y1="92.0" x2="418.9" y2="97.4" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="454.7" cy="79.8" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="454.7" y1="79.8" x2="455.6" y2="72.9" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="425.2" cy="103.5" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="425.2" y1="103.5" x2="422.0" y2="95.4" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="468.2" cy="65.6" r="3.2" fill="var(--h-graphite)" opacity="0.7"/>
<line x1="468.2" y1="65.6" x2="468.6" y2="64.3" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="90.4" cy="250.5" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="84.2" cy="234.1" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="79.2" cy="254.6" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="97.7" cy="246.2" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="82.5" cy="253.1" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="90.1" cy="251.1" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="77.0" cy="240.3" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="99.0" cy="252.4" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="81.3" cy="300.2" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="95.1" cy="260.8" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="83.4" cy="232.8" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="99.2" cy="246.7" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="81.8" cy="263.4" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="97.3" cy="251.6" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="81.3" cy="279.5" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="90.2" cy="232.6" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="93.0" cy="250.3" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="81.5" cy="258.2" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="84.8" cy="278.1" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="84.3" cy="251.8" r="3.2" fill="var(--h-graphite)" opacity="0.6"/>
<circle cx="139" cy="210" r="5.5" fill="var(--h-cherry)"/>
<circle cx="139" cy="210" r="11" fill="none" stroke="var(--h-cherry)" stroke-width="1.8"/>
<polyline points="378.0,276.1 382.0,274.7 386.0,272.6 390.0,269.4 394.0,265.1 398.0,259.5 402.0,252.8 406.0,245.1 410.0,237.2 414.0,229.7 418.0,223.5 422.0,219.4 426.0,218.0 430.0,219.4 434.0,223.5 438.0,229.7 442.0,237.2 446.0,245.1 450.0,252.8 454.0,259.5 458.0,265.1 462.0,269.4 466.0,272.6 470.0,274.7 474.0,276.1" fill="none" stroke="var(--h-cherry)" stroke-width="2.5"/>
<polygon points="378,278 378.0,276.1 382.0,274.7 386.0,272.6 390.0,269.4 394.0,265.1 398.0,259.5 402.0,252.8 406.0,245.1 410.0,237.2 414.0,229.7 418.0,223.5 422.0,219.4 426.0,218.0 430.0,219.4 434.0,223.5 438.0,229.7 442.0,237.2 446.0,245.1 450.0,252.8 454.0,259.5 458.0,265.1 462.0,269.4 466.0,272.6 470.0,274.7 474.0,276.1 474,278" fill="var(--h-cherry)" opacity="0.14"/>
<text x="340" y="296" text-anchor="middle" font-size="12" fill="var(--h-graphite)">The last two matter later. Anomaly detection is clustering asked from the other side, and density estimation is what generative models grew out of.</text>
</svg>

**Clustering** puts rows into groups so that rows in a group resemble each
other. Customer segments, documents about the same topic, patients who respond
to treatment in the same way. This is the next page, and it is the heaviest
project in the trimester.

**Dimensionality reduction** replaces many columns with a few that carry most of
the same information. You use it to see data that has fifty columns, and to
shrink a table before a model reads it. That is the page after.

**Anomaly detection** finds the rows unlike all the others. Fraud, equipment
about to fail, an intrusion in a network log. It is the same question clustering
asks, turned around: instead of who belongs together, who belongs with nobody.

**Density estimation** learns what typical looks like, so that you can score how
unusual a new row is, or generate new rows that resemble the data. You will not
use it this trimester. It is worth knowing the name, because the generative
models in trimester three are this family grown very large.

## The problem: there is no scoreboard

Supervised learning has a referee. You hide some rows, predict them, compare
against what actually happened, and the number that comes back does not care
what you hoped for.

Unsupervised learning has nothing to compare against. You can hold rows back,
but when you cluster them there is no answer waiting on the other side.

That sounds like an inconvenience. It is worse than that.

## Every algorithm always answers

<svg viewBox="0 0 680 262" role="img" aria-labelledby="u3-title u3-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="u3-title">k-means finding three clusters in pure random noise</title>
<desc id="u3-desc">On the left, one hundred and ninety uniformly random points with no structure whatsoever. On the right, the same points after k-means was asked for three clusters. It returns three clean, confident groups, because it has no way to report that there was nothing there.</desc>
<text x="139" y="24" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-graphite)">uniform random noise</text>
<rect x="5" y="32" width="268" height="168" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="541" y="24" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-cherry)">the same points, k-means with k = 3</text>
<rect x="407" y="32" width="268" height="168" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<circle cx="132.7" cy="92.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="180.3" cy="168.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="17.7" cy="134.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="83.0" cy="70.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="186.3" cy="101.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="153.4" cy="92.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="51.0" cy="124.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="55.2" cy="55.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="29.6" cy="68.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="33.5" cy="88.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="98.6" cy="130.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="223.9" cy="187.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="30.1" cy="54.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="141.2" cy="176.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="259.8" cy="49.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="42.9" cy="127.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="48.5" cy="143.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="169.1" cy="165.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="187.8" cy="182.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="57.5" cy="69.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="114.3" cy="128.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="162.8" cy="119.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="110.4" cy="185.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="195.1" cy="46.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="257.1" cy="91.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="103.4" cy="136.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="186.1" cy="90.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="43.2" cy="155.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="105.1" cy="114.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="215.9" cy="116.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="22.0" cy="68.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="121.7" cy="113.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="70.1" cy="126.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="111.3" cy="75.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="40.4" cy="108.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="59.2" cy="87.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="24.1" cy="149.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="100.4" cy="95.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="27.9" cy="122.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="66.8" cy="148.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="133.1" cy="48.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="134.3" cy="48.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="56.6" cy="53.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="105.3" cy="162.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="200.6" cy="55.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="16.7" cy="150.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="206.1" cy="139.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="74.9" cy="188.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="24.9" cy="98.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="259.0" cy="42.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="139.9" cy="186.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="95.0" cy="73.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="221.3" cy="95.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="71.9" cy="112.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="133.4" cy="97.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="80.1" cy="49.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="236.8" cy="166.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="87.2" cy="60.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="84.0" cy="50.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="142.8" cy="87.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="189.8" cy="158.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="85.7" cy="152.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="184.5" cy="87.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="47.7" cy="58.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="119.2" cy="154.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="122.9" cy="45.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="153.9" cy="97.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="243.1" cy="47.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="203.6" cy="128.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="160.9" cy="56.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="210.7" cy="104.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="101.2" cy="135.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="197.5" cy="106.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="19.2" cy="84.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="239.1" cy="71.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="237.6" cy="55.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="147.7" cy="73.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="109.1" cy="175.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="102.6" cy="143.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="246.6" cy="88.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="149.3" cy="97.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="45.9" cy="110.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="188.8" cy="131.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="75.9" cy="129.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="95.3" cy="88.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="50.2" cy="176.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="92.5" cy="87.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="203.4" cy="92.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="246.8" cy="135.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="22.4" cy="117.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="125.0" cy="163.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="180.5" cy="139.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="74.1" cy="141.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="249.1" cy="188.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="104.4" cy="148.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="64.9" cy="126.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="69.7" cy="54.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="139.3" cy="86.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="55.3" cy="121.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="165.4" cy="65.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="77.0" cy="122.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="227.0" cy="66.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="71.4" cy="110.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="203.8" cy="131.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="182.0" cy="91.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="256.2" cy="108.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="183.8" cy="138.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="196.6" cy="142.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="139.0" cy="136.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="91.2" cy="169.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="71.0" cy="109.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="77.5" cy="183.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="214.3" cy="147.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="247.2" cy="101.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="111.5" cy="60.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="237.5" cy="142.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="46.2" cy="95.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="224.0" cy="99.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="209.5" cy="129.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="168.2" cy="151.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="115.9" cy="133.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="110.4" cy="130.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="215.2" cy="164.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="65.9" cy="152.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="255.8" cy="112.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="28.1" cy="66.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="231.6" cy="68.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="104.0" cy="81.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="90.8" cy="169.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="229.6" cy="66.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="67.4" cy="59.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="21.1" cy="144.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="18.2" cy="164.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="55.5" cy="84.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="88.6" cy="161.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="60.6" cy="143.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="228.8" cy="100.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="40.4" cy="88.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="148.0" cy="123.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="145.8" cy="93.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="213.6" cy="115.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="172.6" cy="120.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="172.2" cy="132.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="117.9" cy="113.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="192.3" cy="148.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="244.4" cy="117.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="227.2" cy="87.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="252.2" cy="89.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="120.9" cy="129.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="165.7" cy="78.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="223.1" cy="170.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="30.5" cy="174.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="35.9" cy="181.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="17.1" cy="153.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="43.1" cy="88.6" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="167.7" cy="47.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="253.2" cy="79.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="250.5" cy="185.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="71.5" cy="52.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="132.9" cy="159.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="202.7" cy="127.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="149.7" cy="143.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="74.9" cy="177.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="165.5" cy="49.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="259.7" cy="76.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="246.5" cy="136.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="88.9" cy="53.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="163.8" cy="91.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="18.1" cy="156.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="134.6" cy="81.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="219.8" cy="77.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="99.2" cy="133.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="228.9" cy="43.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="135.3" cy="161.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="169.9" cy="110.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="104.7" cy="155.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="110.6" cy="99.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="46.5" cy="109.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="251.2" cy="79.7" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="77.5" cy="128.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="40.4" cy="80.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="171.7" cy="164.4" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="150.9" cy="101.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="158.1" cy="134.0" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="91.8" cy="137.5" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="262.4" cy="141.1" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="139.6" cy="121.9" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="57.9" cy="130.8" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="65.8" cy="142.3" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="106.0" cy="138.2" r="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<circle cx="534.7" cy="92.7" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="582.3" cy="168.9" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="419.7" cy="134.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="485.0" cy="70.1" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="588.3" cy="101.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="555.4" cy="92.1" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="453.0" cy="124.9" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="457.2" cy="55.9" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="431.6" cy="68.8" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="435.5" cy="88.3" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="500.6" cy="130.1" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="625.9" cy="187.2" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="432.1" cy="54.6" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="543.2" cy="176.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="661.8" cy="49.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="444.9" cy="127.4" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="450.5" cy="143.7" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="571.1" cy="165.8" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="589.8" cy="182.4" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="459.5" cy="69.3" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="516.3" cy="128.0" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="564.8" cy="119.4" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="512.4" cy="185.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="597.1" cy="46.8" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="659.1" cy="91.8" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="505.4" cy="136.3" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="588.1" cy="90.3" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="445.2" cy="155.2" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="507.1" cy="114.3" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="617.9" cy="116.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="424.0" cy="68.3" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="523.7" cy="113.2" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="472.1" cy="126.8" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="513.3" cy="75.8" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="442.4" cy="108.6" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="461.2" cy="87.0" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="426.1" cy="149.1" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="502.4" cy="95.7" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="429.9" cy="122.0" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="468.8" cy="148.3" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="535.1" cy="48.1" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="536.3" cy="48.5" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="458.6" cy="53.2" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="507.3" cy="162.0" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="602.6" cy="55.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="418.7" cy="150.3" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="608.1" cy="139.4" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="476.9" cy="188.7" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="426.9" cy="98.4" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="661.0" cy="42.2" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="541.9" cy="186.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="497.0" cy="73.5" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="623.3" cy="95.4" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="473.9" cy="112.0" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="535.4" cy="97.2" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="482.1" cy="49.9" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="638.8" cy="166.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="489.2" cy="60.8" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="486.0" cy="50.3" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="544.8" cy="87.0" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="591.8" cy="158.3" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="487.7" cy="152.3" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="586.5" cy="87.3" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="449.7" cy="58.8" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="521.2" cy="154.3" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="524.9" cy="45.0" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="555.9" cy="97.5" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="645.1" cy="47.6" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="605.6" cy="128.2" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="562.9" cy="56.7" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="612.7" cy="104.1" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="503.2" cy="135.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="599.5" cy="106.6" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="421.2" cy="84.9" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="641.1" cy="71.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="639.6" cy="55.2" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="549.7" cy="73.2" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="511.1" cy="175.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="504.6" cy="143.8" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="648.6" cy="88.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="551.3" cy="97.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="447.9" cy="110.9" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="590.8" cy="131.7" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="477.9" cy="129.8" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="497.3" cy="88.6" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="452.2" cy="176.6" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="494.5" cy="87.0" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="605.4" cy="92.4" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="648.8" cy="135.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="424.4" cy="117.8" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="527.0" cy="163.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="582.5" cy="139.5" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="476.1" cy="141.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="651.1" cy="188.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="506.4" cy="148.6" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="466.9" cy="126.0" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="471.7" cy="54.0" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="541.3" cy="86.7" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="457.3" cy="121.2" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="567.4" cy="65.3" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="479.0" cy="122.0" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="629.0" cy="66.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="473.4" cy="110.4" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="605.8" cy="131.5" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="584.0" cy="91.8" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="658.2" cy="108.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="585.8" cy="138.2" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="598.6" cy="142.3" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="541.0" cy="136.6" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="493.2" cy="169.9" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="473.0" cy="109.4" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="479.5" cy="183.2" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="616.3" cy="147.7" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="649.2" cy="101.4" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="513.5" cy="60.8" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="639.5" cy="142.5" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="448.2" cy="95.1" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="626.0" cy="99.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="611.5" cy="129.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="570.2" cy="151.0" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="517.9" cy="133.8" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="512.4" cy="130.9" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="617.2" cy="164.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="467.9" cy="152.3" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="657.8" cy="112.6" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="430.1" cy="66.4" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="633.6" cy="68.5" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="506.0" cy="81.3" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="492.8" cy="169.7" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="631.6" cy="66.7" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="469.4" cy="59.8" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="423.1" cy="144.4" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="420.2" cy="164.7" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="457.5" cy="84.1" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="490.6" cy="161.9" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="462.6" cy="143.8" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="630.8" cy="100.2" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="442.4" cy="88.6" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="550.0" cy="123.6" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="547.8" cy="93.6" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="615.6" cy="115.2" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="574.6" cy="120.8" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="574.2" cy="132.5" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="519.9" cy="113.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="594.3" cy="148.8" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="646.4" cy="117.3" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="629.2" cy="87.8" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="654.2" cy="89.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="522.9" cy="129.9" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="567.7" cy="78.4" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="625.1" cy="170.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="432.5" cy="174.0" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="437.9" cy="181.6" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="419.1" cy="153.1" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="445.1" cy="88.6" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="569.7" cy="47.1" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="655.2" cy="79.5" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="652.5" cy="185.8" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="473.5" cy="52.9" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="534.9" cy="159.4" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="604.7" cy="127.3" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="551.7" cy="143.2" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="476.9" cy="177.1" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="567.5" cy="49.0" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="661.7" cy="76.7" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="648.5" cy="136.4" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="490.9" cy="53.3" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="565.8" cy="91.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="420.1" cy="156.2" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="536.6" cy="81.8" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="621.8" cy="77.9" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="501.2" cy="133.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="630.9" cy="43.5" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="537.3" cy="161.2" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="571.9" cy="110.7" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="506.7" cy="155.9" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="512.6" cy="99.4" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="448.5" cy="109.9" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="653.2" cy="79.7" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="479.5" cy="128.1" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="442.4" cy="80.9" r="3.1" fill="var(--h-graphite)" opacity="0.9"/>
<circle cx="573.7" cy="164.4" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="552.9" cy="101.8" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="560.1" cy="134.0" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="493.8" cy="137.5" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="664.4" cy="141.1" r="3.1" fill="var(--h-cyan)" opacity="0.9"/>
<circle cx="541.6" cy="121.9" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="459.9" cy="130.8" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="467.8" cy="142.3" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="508.0" cy="138.2" r="3.1" fill="var(--h-cherry)" opacity="0.9"/>
<circle cx="490.6" cy="148.1" r="7.5" fill="var(--md-default-bg-color)" stroke="var(--h-cherry)" stroke-width="2.5"/>
<line x1="486.6" y1="148.1" x2="494.6" y2="148.1" stroke="var(--h-cherry)" stroke-width="2"/>
<line x1="490.6" y1="144.1" x2="490.6" y2="152.1" stroke="var(--h-cherry)" stroke-width="2"/>
<circle cx="614.5" cy="108.8" r="7.5" fill="var(--md-default-bg-color)" stroke="var(--h-cyan)" stroke-width="2.5"/>
<line x1="610.5" y1="108.8" x2="618.5" y2="108.8" stroke="var(--h-cyan)" stroke-width="2"/>
<line x1="614.5" y1="104.8" x2="614.5" y2="112.8" stroke="var(--h-cyan)" stroke-width="2"/>
<circle cx="487.2" cy="76.2" r="7.5" fill="var(--md-default-bg-color)" stroke="var(--h-graphite)" stroke-width="2.5"/>
<line x1="483.2" y1="76.2" x2="491.2" y2="76.2" stroke="var(--h-graphite)" stroke-width="2"/>
<line x1="487.2" y1="72.2" x2="487.2" y2="80.2" stroke="var(--h-graphite)" stroke-width="2"/>
<text x="139" y="222" text-anchor="middle" font-size="11" fill="var(--h-space)">there is no structure in this data at all</text>
<text x="541" y="222" text-anchor="middle" font-size="11" font-weight="700" fill="var(--h-cherry)">three clean groups, and a silhouette score of 0.39</text>
<text x="340" y="252" text-anchor="middle" font-size="12" fill="var(--h-graphite)">It was asked for three groups. It returned three groups. There is no setting that makes it say there was nothing there.</text>
</svg>

Those points on the left are uniform random noise. There is no structure in them
of any kind. On the right is the same data after k-means was asked for three
clusters, and the silhouette score of that result is 0.39, which is the sort of
number people quote in a report as evidence of moderate structure.

Run it yourself. It is four lines.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

rng = np.random.default_rng(0)
noise = rng.random((300, 2))
labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(noise)
print(silhouette_score(noise, labels))
```

Nothing went wrong. k-means was asked for three groups and it produced three
groups, which is the only thing it knows how to do. There is no argument you can
pass that makes it reply that there was nothing there.

This is not a quirk of k-means. Hierarchical clustering will build you a tree out
of noise. DBSCAN will find dense patches in it. PCA will happily report the
principal components of random numbers and tell you how much variance each one
explains.

!!! warning "An unsupervised algorithm never returns nothing"

    So "the algorithm found three customer segments" is not a finding. It is a
    description of what you asked for.

    You met this as a warning on the Framing a Problem page, before you had the
    tools to see it happen. Now you have seen it happen. Every claim you make
    for the rest of this unit has to survive the question: would this result
    have appeared even if there were no structure in my data at all?

## Three weaker questions you can ask instead

You cannot ask whether the result is right. You can ask three other things, and
none of them is as good.

<svg viewBox="0 0 680 262" role="img" aria-labelledby="u4-title u4-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="u4-title">Three questions you can ask instead of is this right</title>
<desc id="u4-desc">Is it tight asks about geometry. Is it stable asks whether the result survives a different random seed or subsample. Is it useful asks whether it helps a model or a person, and it is the only one that reaches the world.</desc>
<rect x="200" y="8" width="280" height="40" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-dasharray="5 4"/>
<text x="340" y="28" dy="0.36em" text-anchor="middle" font-size="13" font-weight="700" fill="var(--h-graphite)">is this right? you cannot ask this</text>
<polyline points="340,48 340,66 116,66 116,84" fill="none" stroke="var(--h-steel)" stroke-width="1.5"/>
<rect x="5" y="84" width="222" height="110" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="116" y="114" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">is it tight?</text>
<text x="116" y="138" text-anchor="middle" font-size="11" fill="var(--h-graphite)" opacity="0.92">compact groups, well separated</text>
<text x="116" y="154" text-anchor="middle" font-size="11" fill="var(--h-graphite)" opacity="0.92">silhouette and friends</text>
<text x="116" y="180" text-anchor="middle" font-size="10" font-weight="700" fill="var(--h-space)" opacity="1">geometry only, says nothing about meaning</text>
<polyline points="340,48 340,66 344,66 344,84" fill="none" stroke="var(--h-steel)" stroke-width="1.5"/>
<rect x="233" y="84" width="222" height="110" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="344" y="114" text-anchor="middle" font-size="14" font-weight="700" fill="var(--md-default-fg-color)">is it stable?</text>
<text x="344" y="138" text-anchor="middle" font-size="11" fill="var(--h-graphite)" opacity="0.92">same answer on a new seed</text>
<text x="344" y="154" text-anchor="middle" font-size="11" fill="var(--h-graphite)" opacity="0.92">or on 90 percent of the rows</text>
<text x="344" y="180" text-anchor="middle" font-size="10" font-weight="700" fill="var(--h-space)" opacity="1">if it moves, you found the seed</text>
<polyline points="340,48 340,66 572,66 572,84" fill="none" stroke="var(--h-steel)" stroke-width="1.5"/>
<rect x="461" y="84" width="222" height="110" rx="10" fill="var(--h-cherry)" stroke="var(--h-cherry)"/>
<text x="572" y="114" text-anchor="middle" font-size="14" font-weight="700" fill="#ffffff">is it useful?</text>
<text x="572" y="138" text-anchor="middle" font-size="11" fill="#ffffff" opacity="0.92">does it help a model</text>
<text x="572" y="154" text-anchor="middle" font-size="11" fill="#ffffff" opacity="0.92">or a decision somebody has to make</text>
<text x="572" y="180" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff" opacity="0.85">the only one that reaches the world</text>
<text x="340" y="224" text-anchor="middle" font-size="12" fill="var(--h-graphite)">All three are weaker than a test score, and none of them can tell you that your groups are real.</text>
<text x="340" y="244" text-anchor="middle" font-size="12" fill="var(--h-graphite)">Use at least two, and say which ones you used.</text>
</svg>

**Is it tight?** Internal metrics such as the silhouette score measure whether
the groups are compact and well separated from each other. They are cheap and
they are honest about geometry. They know nothing about meaning, which is
exactly why noise scored 0.39.

**Is it stable?** Run it again with a different random seed. Run it on a random
90 percent of the rows. Do the same rows keep ending up together? If they do,
there is something in the data holding them there. If they scatter, you found
the seed rather than the structure. This is the most underused check in the
whole subject and it costs you a loop.

**Is it useful?** Does the result improve a model downstream, or does it let a
person make a decision they could not make before? This is the only one of the
three that reaches outside your notebook.

Use at least two of them, and say in your write-up which ones you used.

## The one case where you get a score back

There is an escape from all of this, and it is available more often than people
realise.

If the unsupervised step feeds a supervised model, you inherit that model's
scoreboard. Reduce fifty columns to ten with PCA, train your classifier on both
versions, and compare the test scores. Add a cluster label as a feature and see
whether the model gets better.

Now you have a real number, measured against real labels, and the question "did
this help" has an actual answer.

!!! tip "Build it into the pipeline, not before it"

    Put the PCA or the clustering step inside the `Pipeline` you built on the
    Data Preprocessing page, not as a transformation you run on the whole
    dataset first.

    The reason is the one from that page. A PCA fitted on all your data has seen
    the test set, and the score you get back afterwards is flattering and wrong.

## What it is actually used for

| Use | What you get | What you still have to do |
|---|---|---|
| Customer segmentation | Groups of similar customers | Decide whether they are real, and what they mean |
| Topic discovery in documents | Piles of related text | Read some of each pile and name them |
| Fraud and fault detection | A shortlist of odd rows | Have a person look at them |
| Compression and visualisation | A smaller or plottable version | Check what you lost on the way |
| Preprocessing before a model | Fewer or better features | Measure whether it actually helped |

Notice that the right-hand column is never empty. That is the shape of the
subject.

## Hypotheses, not findings

Here is the sentence worth taking away from this page.

Unsupervised learning tells you where to look. It does not tell you that what
you found is there.

"We found four customer segments" is a statement about your algorithm. "We found
four groups, they survive re-running on different subsamples, the marketing team
recognises three of them, and adding them as a feature improved the churn model"
is a statement about your customers. The second one took three extra steps and
it is the only one of the two that anybody should act on.

## What comes next in this unit

| Page | The question it answers |
|---|---|
| **Clustering** | How do you find the groups, and how do you know they are real? |
| **Dimensionality Reduction** | How do you keep the information when you throw away columns? |

## Questions to sit with

1. k-means found three clean clusters in pure noise and scored 0.39. What would
   you have to show somebody before they should believe a clustering result you
   produced?
2. Naming a cluster is a human judgment. What stops that judgment from simply
   confirming what you expected to find before you started?
3. The only check that reaches outside your notebook is whether the result is
   useful. Why do you think it is the one most often skipped?
4. Anomaly detection and clustering ask the same question from opposite sides.
   If your clustering puts six rows in a group of their own, have you found a
   small segment or six anomalies, and how would you decide?
5. Labels are expensive, so most data has none. What does that imply about where
   the real opportunities in machine learning are, compared with where the
   attention goes?

## Next

The biggest of the four families, and the one with the heaviest project attached
to it.

[Clustering](clustering.md){ .h-button }

Worth your time: the
[scikit-learn clustering guide](https://scikit-learn.org/stable/modules/clustering.html)
opens with a chart comparing every algorithm on the same awkward datasets, and
it is the single most useful page in their documentation.
