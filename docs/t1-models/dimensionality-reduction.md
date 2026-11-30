# Dimensionality Reduction

<span class="badge badge--time">70 min</span>
<span class="badge badge--level">Classic models</span>
<span class="badge">Needs: Clustering</span>

How to throw away columns without throwing away what is in them. By the end of
this page you can run PCA correctly, decide how many components to keep, read
what a component is made of, and know which of these methods you are allowed to
put in front of a model.

## Why this matters

Every page in this group has had a quiet assumption behind it: that you can
look at your data, and that distance between two rows means something. Both of
those stop being true as columns pile up, and they stop being true faster than
most people expect.

You cannot plot thirty columns. You cannot plot four. And the clustering you ran
last page gets worse with every column you add, for a reason that is worth
seeing rather than being told.

## The curse of dimensionality

Here are all the distances between 400 random points, first with two columns,
then with ten, fifty and two hundred.

<svg viewBox="0 0 680 210" role="img" aria-labelledby="r1-title r1-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="r1-title">Distances stop telling things apart as columns are added</title>
<desc id="r1-desc">The distribution of all pairwise distances between 400 random points, in 2, 10, 50 and 200 columns. Each distribution is drawn on its own scale. With two columns the distances are spread widely, and the farthest pair of points is 654 times further apart than the closest pair. By 200 columns the distribution has collapsed into a narrow spike and that ratio has fallen to 1.4, so near and far have almost stopped being different.</desc>
<rect x="5" y="56" width="152" height="120" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="81" y="36" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">2 columns</text>
<text x="81" y="50" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--h-space)">farthest / nearest = 653.9</text>
<rect x="13.0" y="151.7" width="2.7" height="6.3" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="16.0" y="140.6" width="2.7" height="17.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="18.9" y="130.6" width="2.7" height="27.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="21.9" y="122.4" width="2.7" height="35.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="24.8" y="114.1" width="2.7" height="43.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="27.8" y="103.6" width="2.7" height="54.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="30.7" y="97.6" width="2.7" height="60.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="33.7" y="91.5" width="2.7" height="66.5" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="36.7" y="88.6" width="2.7" height="69.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="39.6" y="84.4" width="2.7" height="73.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="42.6" y="81.4" width="2.7" height="76.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="45.5" y="77.8" width="2.7" height="80.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="48.5" y="74.8" width="2.7" height="83.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="51.4" y="72.2" width="2.7" height="85.8" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="54.4" y="73.4" width="2.7" height="84.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="57.3" y="72.0" width="2.7" height="86.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="60.3" y="75.4" width="2.7" height="82.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="63.3" y="73.6" width="2.7" height="84.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="66.2" y="75.4" width="2.7" height="82.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="69.2" y="79.2" width="2.7" height="78.8" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="72.1" y="80.6" width="2.7" height="77.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="75.1" y="84.9" width="2.7" height="73.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="78.0" y="86.5" width="2.7" height="71.5" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="81.0" y="92.1" width="2.7" height="65.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="84.0" y="96.6" width="2.7" height="61.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="86.9" y="99.8" width="2.7" height="58.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="89.9" y="102.5" width="2.7" height="55.5" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="92.8" y="109.4" width="2.7" height="48.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="95.8" y="117.6" width="2.7" height="40.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="98.7" y="122.8" width="2.7" height="35.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="101.7" y="127.6" width="2.7" height="30.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="104.7" y="134.6" width="2.7" height="23.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="107.6" y="138.5" width="2.7" height="19.5" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="110.6" y="145.8" width="2.7" height="12.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="113.5" y="147.9" width="2.7" height="10.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="116.5" y="151.0" width="2.7" height="7.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="119.4" y="152.4" width="2.7" height="5.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="122.4" y="154.0" width="2.7" height="4.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="125.3" y="155.8" width="2.7" height="2.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="128.3" y="156.9" width="2.7" height="1.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="131.3" y="157.0" width="2.7" height="1.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="134.2" y="157.5" width="2.7" height="0.5" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="137.2" y="157.6" width="2.7" height="0.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="140.1" y="157.8" width="2.7" height="0.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="143.1" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="146.0" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<line x1="13" y1="158" x2="149" y2="158" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="13" y="170" font-size="9" fill="var(--h-space)">0</text>
<text x="149" y="170" text-anchor="end" font-size="9" fill="var(--h-space)">1.4</text>
<rect x="175" y="56" width="152" height="120" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="251" y="36" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">10 columns</text>
<text x="251" y="50" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--h-space)">farthest / nearest = 7.1</text>
<rect x="183.0" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="186.0" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="188.9" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="191.9" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="194.8" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="197.8" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="200.7" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="203.7" y="157.9" width="2.7" height="0.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="206.7" y="157.8" width="2.7" height="0.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="209.6" y="157.7" width="2.7" height="0.3" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="212.6" y="157.2" width="2.7" height="0.8" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="215.5" y="156.6" width="2.7" height="1.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="218.5" y="154.9" width="2.7" height="3.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="221.4" y="153.3" width="2.7" height="4.7" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="224.4" y="149.6" width="2.7" height="8.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="227.3" y="146.9" width="2.7" height="11.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="230.3" y="140.6" width="2.7" height="17.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="233.3" y="134.4" width="2.7" height="23.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="236.2" y="126.2" width="2.7" height="31.8" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="239.2" y="116.7" width="2.7" height="41.3" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="242.1" y="108.6" width="2.7" height="49.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="245.1" y="98.1" width="2.7" height="59.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="248.0" y="86.7" width="2.7" height="71.3" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="251.0" y="81.1" width="2.7" height="76.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="254.0" y="74.1" width="2.7" height="83.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="256.9" y="72.0" width="2.7" height="86.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="259.9" y="73.5" width="2.7" height="84.5" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="262.8" y="75.0" width="2.7" height="83.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="265.8" y="84.8" width="2.7" height="73.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="268.7" y="92.3" width="2.7" height="65.7" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="271.7" y="105.1" width="2.7" height="52.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="274.7" y="114.8" width="2.7" height="43.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="277.6" y="125.1" width="2.7" height="32.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="280.6" y="134.3" width="2.7" height="23.7" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="283.5" y="142.3" width="2.7" height="15.7" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="286.5" y="147.0" width="2.7" height="11.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="289.4" y="151.1" width="2.7" height="6.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="292.4" y="154.4" width="2.7" height="3.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="295.3" y="155.8" width="2.7" height="2.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="298.3" y="156.9" width="2.7" height="1.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="301.3" y="157.4" width="2.7" height="0.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="304.2" y="157.6" width="2.7" height="0.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="307.2" y="157.9" width="2.7" height="0.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="310.1" y="157.9" width="2.7" height="0.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="313.1" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="316.0" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<line x1="183" y1="158" x2="319" y2="158" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="183" y="170" font-size="9" fill="var(--h-space)">0</text>
<text x="319" y="170" text-anchor="end" font-size="9" fill="var(--h-space)">2.3</text>
<rect x="345" y="56" width="152" height="120" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="421" y="36" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">50 columns</text>
<text x="421" y="50" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--h-space)">farthest / nearest = 2.4</text>
<rect x="353.0" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="356.0" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="358.9" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="361.9" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="364.8" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="367.8" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="370.7" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="373.7" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="376.7" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="379.6" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="382.6" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="385.5" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="388.5" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="391.4" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="394.4" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="397.3" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="400.3" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="403.3" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="406.2" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="409.2" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="412.1" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="415.1" y="157.9" width="2.7" height="0.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="418.0" y="157.8" width="2.7" height="0.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="421.0" y="157.3" width="2.7" height="0.7" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="424.0" y="155.9" width="2.7" height="2.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="426.9" y="152.9" width="2.7" height="5.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="429.9" y="146.9" width="2.7" height="11.1" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="432.8" y="136.6" width="2.7" height="21.4" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="435.8" y="120.4" width="2.7" height="37.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="438.7" y="103.2" width="2.7" height="54.8" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="441.7" y="84.2" width="2.7" height="73.8" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="444.7" y="73.1" width="2.7" height="84.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="447.6" y="72.0" width="2.7" height="86.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="450.6" y="82.7" width="2.7" height="75.3" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="453.5" y="100.3" width="2.7" height="57.7" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="456.5" y="120.1" width="2.7" height="37.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="459.4" y="135.4" width="2.7" height="22.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="462.4" y="147.2" width="2.7" height="10.8" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="465.3" y="153.4" width="2.7" height="4.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="468.3" y="156.1" width="2.7" height="1.9" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="471.3" y="157.4" width="2.7" height="0.6" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="474.2" y="157.8" width="2.7" height="0.2" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="477.2" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="480.1" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="483.1" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<rect x="486.0" y="158.0" width="2.7" height="0.0" fill="var(--h-graphite)" opacity="0.55"/>
<line x1="353" y1="158" x2="489" y2="158" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="353" y="170" font-size="9" fill="var(--h-space)">0</text>
<text x="489" y="170" text-anchor="end" font-size="9" fill="var(--h-space)">4.1</text>
<rect x="515" y="56" width="152" height="120" rx="9" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<text x="591" y="36" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">200 columns</text>
<text x="591" y="50" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--h-cherry)">farthest / nearest = 1.4</text>
<rect x="523.0" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="526.0" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="528.9" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="531.9" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="534.8" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="537.8" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="540.7" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="543.7" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="546.7" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="549.6" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="552.6" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="555.5" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="558.5" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="561.4" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="564.4" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="567.3" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="570.3" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="573.3" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="576.2" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="579.2" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="582.1" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="585.1" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="588.0" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="591.0" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="594.0" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="596.9" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="599.9" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="602.8" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="605.8" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="608.7" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="611.7" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="614.7" y="157.9" width="2.7" height="0.1" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="617.6" y="157.3" width="2.7" height="0.7" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="620.6" y="153.8" width="2.7" height="4.2" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="623.5" y="141.2" width="2.7" height="16.8" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="626.5" y="116.2" width="2.7" height="41.8" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="629.4" y="84.9" width="2.7" height="73.1" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="632.4" y="72.0" width="2.7" height="86.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="635.3" y="90.3" width="2.7" height="67.7" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="638.3" y="122.8" width="2.7" height="35.2" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="641.3" y="145.6" width="2.7" height="12.4" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="644.2" y="155.2" width="2.7" height="2.8" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="647.2" y="157.6" width="2.7" height="0.4" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="650.1" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="653.1" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<rect x="656.0" y="158.0" width="2.7" height="0.0" fill="var(--h-cherry)" opacity="0.8"/>
<line x1="523" y1="158" x2="659" y2="158" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="523" y="170" font-size="9" fill="var(--h-space)">0</text>
<text x="659" y="170" text-anchor="end" font-size="9" fill="var(--h-space)">7.1</text>
<text x="340" y="18" text-anchor="middle" font-size="11.5" fill="var(--h-space)">All 79,800 distances between 400 random points, each panel on its own scale.</text>
<text x="340" y="198" text-anchor="middle" font-size="12" fill="var(--h-graphite)">By 200 columns every point is about the same distance from every other point.</text>
</svg>

Read the number above each panel. With two columns, the farthest pair of points
is **654 times** further apart than the closest pair. With two hundred columns
that number is **1.4**.

Nothing is broken. This is what distance does in high dimensions. Add a column
and every pair of points gains a bit of separation, and because every pair
gains it, the differences between pairs get swamped. Eventually every point is
about equally far from every other point.

Now reread the methods you just learned. k-means assigns each point to the
nearest centre. DBSCAN looks for places where points are packed closer than
usual. k-nearest neighbours finds the closest rows. All three are asking a
question that has stopped having a useful answer.

!!! warning "This is not fixed by having more rows"
    To keep the same density of points as you add columns, you need
    exponentially more rows. Ten points per column sounds modest until you work
    out that twenty columns at that density needs more rows than there are
    people on earth. You are always working with sparse data in high
    dimensions. The only question is whether you know it.

## Selecting columns is not the same as reducing them

There are two different things people mean by getting rid of columns.

**Selection** keeps some of your columns and deletes the rest. You still have
original columns, named and interpretable, and whatever was in the deleted ones
is gone.

**Projection** builds a smaller number of new columns, each one a mixture of all
the original columns. Nothing is deleted outright. Information from every
original column survives somewhere, spread across the new ones, and the price is
that the new columns no longer have names that mean anything on their own.

This page is about projection. PCA is the one you will use.

## What PCA actually does

Picture your rows as points. PCA looks for the direction through that cloud
along which the points are most spread out, and makes that direction the first
new column. Then it looks for the direction of most remaining spread at right
angles to the first, and that becomes the second. And so on.

To reduce, you keep the first few of those directions and drop the rest.

<svg viewBox="0 0 680 312" role="img" aria-labelledby="r2-title r2-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="r2-title">Projecting a two column cloud down onto one line</title>
<desc id="r2-desc">The same tilted cloud of points twice, with a line drawn through it and every point dropped onto that line at a right angle. On the left the line follows the long axis of the cloud, the projected points stay spread out along it, and 92 per cent of the variance survives. On the right the line runs across the cloud instead, the projected points pile up near the middle, and only 8 per cent of the variance survives. Reducing to one column is choosing which line to use.</desc>
<rect x="5" y="42" width="306" height="216" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<text x="158" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--h-cherry)">the direction PCA picks</text>
<text x="158" y="35" text-anchor="middle" font-size="10.4" fill="var(--h-space)">the points stay spread out</text>
<line x1="71.8" y1="195.8" x2="244.2" y2="104.2" stroke="var(--h-cherry)" stroke-width="2.2"/>
<line x1="123.4" y1="139.9" x2="135.2" y2="162.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="155.1" y1="155.4" x2="153.5" y2="152.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="231.8" y1="130.0" x2="223.9" y2="115.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="174.8" y1="115.6" x2="185.4" y2="135.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="100.1" y1="187.5" x2="97.3" y2="182.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="154.2" y1="138.2" x2="159.9" y2="149.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="142.1" y1="172.5" x2="136.3" y2="161.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="168.1" y1="150.1" x2="165.8" y2="145.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="109.6" y1="202.5" x2="98.5" y2="181.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="181.8" y1="167.3" x2="169.4" y2="143.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="175.9" y1="156.7" x2="169.2" y2="144.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="221.7" y1="119.1" x2="220.5" y2="116.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="168.2" y1="134.7" x2="172.3" y2="142.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="165.6" y1="112.0" x2="179.7" y2="138.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="110.0" y1="192.6" x2="103.0" y2="179.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="241.0" y1="92.8" x2="246.4" y2="103.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="91.2" y1="196.3" x2="86.8" y2="187.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="204.0" y1="129.6" x2="202.3" y2="126.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="157.3" y1="174.0" x2="147.5" y2="155.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="136.2" y1="185.2" x2="126.4" y2="166.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="140.5" y1="172.6" x2="135.0" y2="162.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="142.5" y1="177.7" x2="134.4" y2="162.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="175.5" y1="142.6" x2="174.7" y2="141.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="161.0" y1="160.6" x2="155.9" y2="151.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="210.1" y1="105.7" x2="216.9" y2="118.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="89.9" y1="185.8" x2="90.1" y2="186.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="159.8" y1="148.5" x2="160.0" y2="148.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="119.8" y1="155.4" x2="126.0" y2="167.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="187.5" y1="128.5" x2="189.9" y2="133.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="80.0" y1="193.9" x2="79.0" y2="192.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="148.3" y1="158.3" x2="147.0" y2="155.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="169.7" y1="147.4" x2="168.2" y2="144.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="97.5" y1="168.2" x2="103.3" y2="179.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="193.9" y1="121.2" x2="197.9" y2="128.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="165.5" y1="142.5" x2="167.0" y2="145.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="194.6" y1="120.6" x2="198.7" y2="128.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="201.0" y1="137.0" x2="196.9" y2="129.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="120.3" y1="164.4" x2="122.6" y2="168.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="139.0" y1="182.8" x2="129.6" y2="165.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="144.9" y1="139.0" x2="152.4" y2="153.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="189.0" y1="134.0" x2="188.8" y2="133.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="192.4" y1="130.9" x2="192.7" y2="131.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="130.1" y1="157.9" x2="133.0" y2="163.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="137.7" y1="162.8" x2="136.9" y2="161.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="131.9" y1="169.5" x2="129.6" y2="165.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="131.3" y1="148.5" x2="137.8" y2="160.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="151.1" y1="153.8" x2="151.0" y2="153.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="161.5" y1="163.5" x2="155.1" y2="151.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="237.1" y1="103.3" x2="239.0" y2="106.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="151.9" y1="180.2" x2="140.7" y2="159.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="139.7" y1="137.2" x2="149.1" y2="154.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="179.5" y1="142.9" x2="177.7" y2="139.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="124.1" y1="169.2" x2="123.6" y2="168.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="133.0" y1="131.9" x2="146.0" y2="156.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="148.3" y1="125.3" x2="160.7" y2="148.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="189.9" y1="133.2" x2="189.8" y2="133.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="106.7" y1="169.9" x2="109.7" y2="175.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="206.8" y1="109.8" x2="212.7" y2="120.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="137.1" y1="138.2" x2="146.6" y2="156.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="168.2" y1="148.4" x2="166.6" y2="145.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="192.5" y1="131.5" x2="192.6" y2="131.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="178.7" y1="122.8" x2="185.5" y2="135.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="199.8" y1="125.6" x2="200.7" y2="127.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="162.9" y1="138.1" x2="166.8" y2="145.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="156.4" y1="143.7" x2="159.4" y2="149.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="180.0" y1="156.9" x2="172.3" y2="142.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="128.0" y1="180.5" x2="122.0" y2="169.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="223.6" y1="155.9" x2="206.7" y2="124.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="132.8" y1="169.1" x2="130.4" y2="164.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="104.5" y1="160.6" x2="111.9" y2="174.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<circle cx="123.4" cy="139.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="155.1" cy="155.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="231.8" cy="130.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="174.8" cy="115.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="100.1" cy="187.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="154.2" cy="138.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="142.1" cy="172.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="168.1" cy="150.1" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="109.6" cy="202.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="181.8" cy="167.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="175.9" cy="156.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="221.7" cy="119.1" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="168.2" cy="134.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="165.6" cy="112.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="110.0" cy="192.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="241.0" cy="92.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="91.2" cy="196.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="204.0" cy="129.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="157.3" cy="174.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="136.2" cy="185.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="140.5" cy="172.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="142.5" cy="177.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="175.5" cy="142.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="161.0" cy="160.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="210.1" cy="105.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="89.9" cy="185.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="159.8" cy="148.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="119.8" cy="155.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="187.5" cy="128.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="80.0" cy="193.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="148.3" cy="158.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="169.7" cy="147.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="97.5" cy="168.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="193.9" cy="121.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="165.5" cy="142.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="194.6" cy="120.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="201.0" cy="137.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="120.3" cy="164.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="139.0" cy="182.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="144.9" cy="139.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="189.0" cy="134.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="192.4" cy="130.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="130.1" cy="157.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="137.7" cy="162.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="131.9" cy="169.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="131.3" cy="148.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="151.1" cy="153.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="161.5" cy="163.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="237.1" cy="103.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="151.9" cy="180.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="139.7" cy="137.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="179.5" cy="142.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="124.1" cy="169.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="133.0" cy="131.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="148.3" cy="125.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="189.9" cy="133.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="106.7" cy="169.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="206.8" cy="109.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="137.1" cy="138.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="168.2" cy="148.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="192.5" cy="131.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="178.7" cy="122.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="199.8" cy="125.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="162.9" cy="138.1" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="156.4" cy="143.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="180.0" cy="156.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="128.0" cy="180.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="223.6" cy="155.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="132.8" cy="169.1" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="104.5" cy="160.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="135.2" cy="162.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="153.5" cy="152.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="223.9" cy="115.0" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="185.4" cy="135.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="97.3" cy="182.3" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="159.9" cy="149.0" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="136.3" cy="161.6" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="165.8" cy="145.8" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="98.5" cy="181.6" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="169.4" cy="143.9" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="169.2" cy="144.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="220.5" cy="116.8" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="172.3" cy="142.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="179.7" cy="138.5" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="103.0" cy="179.3" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="246.4" cy="103.0" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="86.8" cy="187.9" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="202.3" cy="126.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="147.5" cy="155.6" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="126.4" cy="166.8" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="135.0" cy="162.2" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="134.4" cy="162.5" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="174.7" cy="141.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="155.9" cy="151.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="216.9" cy="118.7" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="90.1" cy="186.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="160.0" cy="148.9" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="126.0" cy="167.0" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="189.9" cy="133.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="79.0" cy="192.0" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="147.0" cy="155.9" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="168.2" cy="144.6" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="103.3" cy="179.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="197.9" cy="128.8" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="167.0" cy="145.2" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="198.7" cy="128.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="196.9" cy="129.3" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="122.6" cy="168.8" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="129.6" cy="165.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="152.4" cy="153.0" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="188.8" cy="133.6" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="192.7" cy="131.5" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="133.0" cy="163.3" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="136.9" cy="161.2" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="129.6" cy="165.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="137.8" cy="160.8" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="151.0" cy="153.7" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="155.1" cy="151.5" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="239.0" cy="106.9" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="140.7" cy="159.2" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="149.1" cy="154.7" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="177.7" cy="139.5" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="123.6" cy="168.3" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="146.0" cy="156.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="160.7" cy="148.6" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="189.8" cy="133.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="109.7" cy="175.7" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="212.7" cy="120.9" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="146.6" cy="156.0" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="166.6" cy="145.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="192.6" cy="131.6" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="185.5" cy="135.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="200.7" cy="127.3" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="166.8" cy="145.3" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="159.4" cy="149.3" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="172.3" cy="142.4" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="122.0" cy="169.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="206.7" cy="124.1" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="130.4" cy="164.7" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<circle cx="111.9" cy="174.5" r="2.9" fill="var(--h-cherry)" opacity="0.95"/>
<rect x="183" y="50" width="120" height="22" rx="11" fill="var(--h-cherry)" stroke="none"/>
<text x="243" y="65" text-anchor="middle" font-size="11" font-weight="600" fill="#ffffff">90% of the spread</text>
<rect x="369" y="42" width="306" height="216" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="522" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--md-default-fg-color)">any other direction</text>
<text x="522" y="35" text-anchor="middle" font-size="10.4" fill="var(--h-space)">the points pile up on top of each other</text>
<line x1="567.8" y1="236.2" x2="476.2" y2="63.8" stroke="var(--h-steel)" stroke-width="2.2"/>
<line x1="487.4" y1="139.9" x2="510.2" y2="127.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="519.1" y1="155.4" x2="523.6" y2="153.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="595.8" y1="130.0" x2="530.0" y2="165.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="538.8" y1="115.6" x2="511.5" y2="130.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="464.1" y1="187.5" x2="524.8" y2="155.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="518.2" y1="138.2" x2="516.3" y2="139.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="506.1" y1="172.5" x2="527.8" y2="161.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="532.1" y1="150.1" x2="524.3" y2="154.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="473.6" y1="202.5" x2="533.1" y2="170.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="545.8" y1="167.3" x2="534.4" y2="173.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="539.9" y1="156.7" x2="528.7" y2="162.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="585.7" y1="119.1" x2="523.2" y2="152.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="532.2" y1="134.7" x2="517.9" y2="142.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="529.6" y1="112.0" x2="507.9" y2="123.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="474.0" y1="192.6" x2="529.1" y2="163.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="605.0" y1="92.8" x2="516.6" y2="139.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="455.2" y1="196.3" x2="526.5" y2="158.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="568.0" y1="129.6" x2="523.7" y2="153.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="521.3" y1="174.0" x2="531.8" y2="168.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="500.2" y1="185.2" x2="531.8" y2="168.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="504.5" y1="172.6" x2="527.5" y2="160.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="506.5" y1="177.7" x2="530.1" y2="165.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="539.5" y1="142.6" x2="522.8" y2="151.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="525.0" y1="160.6" x2="527.1" y2="159.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="574.1" y1="105.7" x2="515.1" y2="137.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="453.9" y1="185.8" x2="521.8" y2="149.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="523.8" y1="148.5" x2="521.8" y2="149.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="483.8" y1="155.4" x2="515.8" y2="138.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="551.5" y1="128.5" x2="519.6" y2="145.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="444.0" y1="193.9" x2="523.0" y2="151.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="512.3" y1="158.3" x2="523.3" y2="152.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="533.7" y1="147.4" x2="523.5" y2="152.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="461.5" y1="168.2" x2="516.2" y2="139.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="557.9" y1="121.2" x2="518.0" y2="142.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="529.5" y1="142.5" x2="520.5" y2="147.2" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="558.6" y1="120.6" x2="517.9" y2="142.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="565.0" y1="137.0" x2="526.1" y2="157.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="484.3" y1="164.4" x2="519.6" y2="145.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="503.0" y1="182.8" x2="531.4" y2="167.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="508.9" y1="139.0" x2="514.5" y2="136.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="553.0" y1="134.0" x2="522.2" y2="150.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="556.4" y1="130.9" x2="521.6" y2="149.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="494.1" y1="157.9" x2="519.1" y2="144.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="501.7" y1="162.8" x2="522.8" y2="151.6" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="495.9" y1="169.5" x2="524.3" y2="154.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="495.3" y1="148.5" x2="515.5" y2="137.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="515.1" y1="153.8" x2="522.1" y2="150.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="525.5" y1="163.5" x2="528.4" y2="162.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="601.1" y1="103.3" x2="520.1" y2="146.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="515.9" y1="180.2" x2="533.2" y2="171.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="503.7" y1="137.2" x2="512.7" y2="132.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="543.5" y1="142.9" x2="523.8" y2="153.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="488.1" y1="169.2" x2="522.5" y2="150.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="497.0" y1="131.9" x2="509.0" y2="125.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="512.3" y1="125.3" x2="509.6" y2="126.7" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="553.9" y1="133.2" x2="522.1" y2="150.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="470.7" y1="169.9" x2="518.9" y2="144.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="570.8" y1="109.8" x2="516.1" y2="138.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="501.1" y1="138.2" x2="512.5" y2="132.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="532.2" y1="148.4" x2="523.6" y2="153.0" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="556.5" y1="131.5" x2="521.9" y2="149.9" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="542.7" y1="122.8" x2="515.3" y2="137.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="563.8" y1="125.6" x2="521.1" y2="148.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="526.9" y1="138.1" x2="518.2" y2="142.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="520.4" y1="143.7" x2="519.0" y2="144.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="544.0" y1="156.9" x2="529.7" y2="164.5" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="492.0" y1="180.5" x2="528.0" y2="161.3" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="587.6" y1="155.9" x2="538.9" y2="181.8" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="496.8" y1="169.1" x2="524.4" y2="154.4" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<line x1="468.5" y1="160.6" x2="514.6" y2="136.1" stroke="var(--h-space)" stroke-width="0.7" opacity="0.38"/>
<circle cx="487.4" cy="139.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="519.1" cy="155.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="595.8" cy="130.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="538.8" cy="115.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="464.1" cy="187.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="518.2" cy="138.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="506.1" cy="172.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="532.1" cy="150.1" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="473.6" cy="202.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="545.8" cy="167.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="539.9" cy="156.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="585.7" cy="119.1" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="532.2" cy="134.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="529.6" cy="112.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="474.0" cy="192.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="605.0" cy="92.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="455.2" cy="196.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="568.0" cy="129.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="521.3" cy="174.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="500.2" cy="185.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="504.5" cy="172.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="506.5" cy="177.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="539.5" cy="142.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="525.0" cy="160.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="574.1" cy="105.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="453.9" cy="185.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="523.8" cy="148.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="483.8" cy="155.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="551.5" cy="128.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="444.0" cy="193.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="512.3" cy="158.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="533.7" cy="147.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="461.5" cy="168.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="557.9" cy="121.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="529.5" cy="142.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="558.6" cy="120.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="565.0" cy="137.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="484.3" cy="164.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="503.0" cy="182.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="508.9" cy="139.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="553.0" cy="134.0" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="556.4" cy="130.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="494.1" cy="157.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="501.7" cy="162.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="495.9" cy="169.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="495.3" cy="148.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="515.1" cy="153.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="525.5" cy="163.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="601.1" cy="103.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="515.9" cy="180.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="503.7" cy="137.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="543.5" cy="142.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="488.1" cy="169.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="497.0" cy="131.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="512.3" cy="125.3" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="553.9" cy="133.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="470.7" cy="169.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="570.8" cy="109.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="501.1" cy="138.2" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="532.2" cy="148.4" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="556.5" cy="131.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="542.7" cy="122.8" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="563.8" cy="125.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="526.9" cy="138.1" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="520.4" cy="143.7" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="544.0" cy="156.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="492.0" cy="180.5" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="587.6" cy="155.9" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="496.8" cy="169.1" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="468.5" cy="160.6" r="2.5" fill="var(--h-graphite)" opacity="0.5"/>
<circle cx="510.2" cy="127.8" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="523.6" cy="153.0" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="530.0" cy="165.0" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="511.5" cy="130.2" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="524.8" cy="155.2" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="516.3" cy="139.2" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="527.8" cy="161.0" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="524.3" cy="154.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="533.1" cy="170.8" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="534.4" cy="173.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="528.7" cy="162.7" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="523.2" cy="152.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="517.9" cy="142.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="507.9" cy="123.6" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="529.1" cy="163.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="516.6" cy="139.8" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="526.5" cy="158.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="523.7" cy="153.2" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="531.8" cy="168.5" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="531.8" cy="168.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="527.5" cy="160.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="530.1" cy="165.2" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="522.8" cy="151.5" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="527.1" cy="159.5" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="515.1" cy="137.1" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="521.8" cy="149.7" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="521.8" cy="149.5" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="515.8" cy="138.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="519.6" cy="145.5" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="523.0" cy="151.9" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="523.3" cy="152.5" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="523.5" cy="152.8" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="516.2" cy="139.1" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="518.0" cy="142.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="520.5" cy="147.2" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="517.9" cy="142.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="526.1" cy="157.7" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="519.6" cy="145.6" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="531.4" cy="167.7" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="514.5" cy="136.0" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="522.2" cy="150.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="521.6" cy="149.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="519.1" cy="144.6" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="522.8" cy="151.6" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="524.3" cy="154.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="515.5" cy="137.8" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="522.1" cy="150.1" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="528.4" cy="162.0" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="520.1" cy="146.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="533.2" cy="171.0" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="512.7" cy="132.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="523.8" cy="153.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="522.5" cy="150.9" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="509.0" cy="125.5" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="509.6" cy="126.7" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="522.1" cy="150.1" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="518.9" cy="144.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="516.1" cy="138.9" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="512.5" cy="132.1" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="523.6" cy="153.0" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="521.9" cy="149.9" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="515.3" cy="137.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="521.1" cy="148.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="518.2" cy="142.8" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="519.0" cy="144.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="529.7" cy="164.5" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="528.0" cy="161.3" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="538.9" cy="181.8" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="524.4" cy="154.4" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<circle cx="514.6" cy="136.1" r="2.9" fill="var(--h-steel)" opacity="0.95"/>
<rect x="547" y="50" width="120" height="22" rx="11" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="607" y="65" text-anchor="middle" font-size="11" font-weight="600" fill="var(--h-space)">10% of the spread</text>
<text x="340" y="288" text-anchor="middle" font-size="12" fill="var(--h-graphite)">Faded dots are the original points. Solid dots are what is left after dropping to one column.</text>
</svg>

Both panels show the same cloud squashed onto a single line. The line on the
left is the one PCA picks, and the points stay spread out along it: **90 per
cent** of the variation survives. The line on the right is at right angles to
it, and the same points pile up on top of each other, keeping **10 per cent**.

That is the entire idea. Reducing dimensions is choosing which directions to
keep, and PCA's answer is to keep the directions where your data varies most,
on the assumption that a direction where nothing varies was not telling you
much.

!!! tip "Why that assumption is usually, but not always, right"
    A column that is nearly constant genuinely carries little information, so
    dropping it is usually safe. But PCA measures spread, not usefulness. It has
    never seen your target column. A small, low-variance direction that happens
    to be exactly what separates your two classes will be discarded without
    hesitation. This is rare, and it is not impossible.

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
X_small = pca.fit_transform(X_scaled)

print(X_small.shape)
print(pca.explained_variance_ratio_)
```

`explained_variance_ratio_` is the fraction of the total variation each
component accounts for. It is the single most useful thing PCA gives you, and
you should look at it every time.

## Scaling decides what PCA finds

Scaling mattered for clustering. For PCA it matters more, and for a reason that
is pure arithmetic rather than a rule of thumb.

PCA looks for directions of maximum variance. Variance has units. A column
measured in thousands has a larger variance than a column measured in tens,
automatically, before anything interesting has happened. So on unscaled data,
PCA finds the column with the biggest numbers and calls it component 1.

Here is a customer table with four columns: tenure in months, monthly charges,
total charges, and support calls.

| | PC1 explains | tenure | monthly | total charges | support calls |
|---|---|---|---|---|---|
| **Raw columns** | 100.0% | 0.009 | 0.010 | **1.000** | 0.000 |
| **After scaling** | 48.6% | 0.567 | 0.424 | 0.706 | 0.023 |

On the raw columns, component 1 explains 100.0 per cent of the variance and its
recipe is one part total charges and nothing else. PCA did not find a pattern.
It found the column measured in thousands. Every other column in the table was
rounded away.

After scaling, component 1 explains a believable 48.6 per cent and mixes three
columns that actually vary together.

!!! warning "The rule"
    Run `StandardScaler` before PCA unless every column is already measured in
    the same unit. There is no warning when you forget, and
    `explained_variance_ratio_` will look magnificent, because explaining one
    column perfectly is easy.
## How many components to keep

Run PCA with every component first, look at what you get, then decide.

<svg viewBox="0 0 680 286" role="img" aria-labelledby="r3-title r3-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="r3-title">Choosing how many components to keep</title>
<desc id="r3-desc">Twelve columns put through PCA. On the left, a bar for each component showing how much of the variance it explains on its own, falling steeply after the third. On the right, the running total, which crosses ninety per cent at 3 components. Keeping 3 of the twelve columns therefore keeps ninety per cent of the variation in the data.</desc>
<rect x="5" y="42" width="306" height="186" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="158" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">What each component explains</text>
<text x="158" y="36" text-anchor="middle" font-size="10.2" fill="var(--h-space)">the scree plot</text>
<rect x="35.0" y="64.0" width="16.2" height="138.0" rx="2" fill="var(--h-cherry)" opacity="0.9"/>
<text x="43.1" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">1</text>
<rect x="56.8" y="120.4" width="16.2" height="81.6" rx="2" fill="var(--h-cherry)" opacity="0.9"/>
<text x="64.9" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">2</text>
<rect x="78.7" y="177.1" width="16.2" height="24.9" rx="2" fill="var(--h-cherry)" opacity="0.9"/>
<text x="86.7" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">3</text>
<rect x="100.5" y="198.2" width="16.2" height="3.8" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<text x="108.6" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">4</text>
<rect x="122.3" y="199.2" width="16.2" height="2.8" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<text x="130.4" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">5</text>
<rect x="144.2" y="200.3" width="16.2" height="1.7" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<text x="152.2" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">6</text>
<rect x="166.0" y="201.0" width="16.2" height="1.0" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<rect x="187.8" y="201.2" width="16.2" height="0.8" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<rect x="209.7" y="201.4" width="16.2" height="0.6" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<rect x="231.5" y="201.5" width="16.2" height="0.5" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<rect x="253.3" y="201.5" width="16.2" height="0.5" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<rect x="275.2" y="201.7" width="16.2" height="0.3" rx="2" fill="var(--h-graphite)" opacity="0.4"/>
<line x1="29" y1="202" x2="301" y2="202" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="25" y="66" text-anchor="end" font-size="9" fill="var(--h-space)">54%</text>
<text x="25" y="202" text-anchor="end" font-size="9" fill="var(--h-space)">0</text>
<rect x="369" y="42" width="306" height="186" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<text x="522" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">What they explain together</text>
<text x="522" y="36" text-anchor="middle" font-size="10.2" fill="var(--h-space)">the running total</text>
<line x1="393" y1="77.8" x2="665" y2="77.8" stroke="var(--h-cherry)" stroke-width="1.5" stroke-dasharray="6 4"/>
<text x="663" y="93.8" text-anchor="end" font-size="9.5" font-weight="600" fill="var(--h-cherry)">90%</text>
<polyline points="399.0,127.7 422.6,83.8 446.3,70.4 469.9,68.4 493.5,66.9 517.2,66.0 540.8,65.5 564.5,65.0 588.1,64.7 611.7,64.4 635.4,64.2 659.0,64.0" fill="none" stroke="var(--h-graphite)" stroke-width="2.1"/>
<circle cx="399.0" cy="127.7" r="2.8" fill="var(--h-graphite)"/>
<circle cx="422.6" cy="83.8" r="2.8" fill="var(--h-graphite)"/>
<circle cx="446.3" cy="70.4" r="4.8" fill="var(--h-cherry)"/>
<circle cx="469.9" cy="68.4" r="2.8" fill="var(--h-graphite)"/>
<circle cx="493.5" cy="66.9" r="2.8" fill="var(--h-graphite)"/>
<circle cx="517.2" cy="66.0" r="2.8" fill="var(--h-graphite)"/>
<circle cx="540.8" cy="65.5" r="2.8" fill="var(--h-graphite)"/>
<circle cx="564.5" cy="65.0" r="2.8" fill="var(--h-graphite)"/>
<circle cx="588.1" cy="64.7" r="2.8" fill="var(--h-graphite)"/>
<circle cx="611.7" cy="64.4" r="2.8" fill="var(--h-graphite)"/>
<circle cx="635.4" cy="64.2" r="2.8" fill="var(--h-graphite)"/>
<circle cx="659.0" cy="64.0" r="2.8" fill="var(--h-graphite)"/>
<line x1="446.3" y1="70.4" x2="446.3" y2="202" stroke="var(--h-cherry)" stroke-width="1.4" stroke-dasharray="3 3"/>
<line x1="393" y1="202" x2="665" y2="202" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="399.0" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">1</text>
<text x="422.6" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">2</text>
<text x="446.3" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">3</text>
<text x="469.9" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">4</text>
<text x="493.5" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">5</text>
<text x="517.2" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">6</text>
<text x="659.0" y="215" text-anchor="middle" font-size="9" fill="var(--h-space)">12</text>
<text x="389" y="68.0" text-anchor="end" font-size="9" fill="var(--h-space)">100%</text>
<text x="340" y="262" text-anchor="middle" font-size="12" fill="var(--h-graphite)">Twelve columns in, and 3 of them hold 90% of the variation. The other 9 are mostly repeating those.</text>
</svg>

The left panel is a **scree plot**: how much each component explains on its own.
The right panel is the running total. Twelve columns went in, and three
components hold 90 per cent of the variation. The other nine are largely
repeating what the first three already said.

Two ways to choose:

- **Pick a threshold.** Keep enough components to reach 90 or 95 per cent. In
  scikit-learn you can ask for this directly by passing a float.
- **Look for the drop.** Keep the components before the scree plot flattens out.

```python
pca = PCA(n_components=0.90)
X_small = pca.fit_transform(X_scaled)

print(pca.n_components_, "components kept")
print(pca.explained_variance_ratio_.cumsum().round(3))
```

!!! tip "Why this elbow is more trustworthy than the last one"
    The Clustering page warned you that the elbow for choosing k is usually
    ambiguous. This one is better behaved, because the quantity on the axis is
    a real proportion of a fixed total rather than a distance that keeps
    shrinking. When the scree plot does flatten clearly, believe it. When it
    declines smoothly with no corner at all, that is also information: your
    columns are not redundant and PCA has little to offer you here.

## Reading the components

A component is a weighted recipe over your original columns, and those weights
are in `pca.components_`. One row per component, one weight per original
column.

```python
import pandas as pd

loadings = pd.DataFrame(
    pca.components_,
    columns=X.columns,
    index=[f"PC{i+1}" for i in range(pca.n_components_)],
)
print(loadings.round(2))
```

Read a row and ask which columns have large weights, and whether they share a
sign. A component with large positive weights on three spending columns is
measuring something you could reasonably call spending. That is a useful thing
to be able to say.

Two cautions, both of which catch people out.

**The sign is arbitrary.** A component and its negative describe the same
direction. Re-run on slightly different data and every weight in a component
may flip. Never report that a component "went up" without saying which
direction you defined as up.

**Components are often not interpretable at all.** The second and third
components frequently come back as a mixture of six columns with mixed signs
and no story. That is a normal result, not a mistake. PCA was built to preserve
variance, not to produce concepts, and it is under no obligation to hand you
something nameable.

## The two jobs, and why they have different rules

People use these methods for two quite different purposes, and the standards
are not the same.

### As preprocessing, before a model

The reduced columns go into a model you will score. Everything you learned about
leakage applies, and PCA is a particularly easy way to leak, because fitting it
on all your data lets the training set learn directions that were computed using
the test set.

```python
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

model = make_pipeline(
    StandardScaler(),
    PCA(n_components=0.90),
    LogisticRegression(max_iter=1000),
)
model.fit(X_train, y_train)
print(model.score(X_test, y_test))
```

Inside the pipeline, both the scaler and the PCA are fit on the training fold
only and merely applied to the test fold. Outside it, you have quietly scored
yourself on data the transformation had already seen.

!!! warning "PCA often does not help, and sometimes hurts"
    It is worth measuring rather than assuming. PCA tends to help models that
    are sensitive to many correlated columns, such as linear models and
    k-nearest neighbours. It tends to do nothing for tree-based models, and it
    can make them clearly worse, because trees split one column at a time and
    PCA replaces interpretable single columns with diagonal mixtures that no
    single split can separate cleanly. If a random forest is your plan, try it
    on the raw columns first.

### As visualisation, to look at the data

Here the reduced columns are not going into a model. You are reducing to two
dimensions so you can plot it, colour it by cluster or by class, and see what
shape the data has.

The standard is lower, because nothing downstream depends on it. But it is not
zero, and the next section is the reason.

## t-SNE and UMAP

PCA is a rotation. It is linear, it is reversible, and the picture it produces
is a faithful flat shadow of your data.

t-SNE and UMAP are not that. They try to place points so that things that were
close stay close, and they will bend, stretch and tear the space to do it. They
produce much more striking pictures than PCA, which is exactly the problem.

<svg viewBox="0 0 680 302" role="img" aria-labelledby="r4-title r4-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="r4-title">The same data through t-SNE at three settings</title>
<desc id="r4-desc">One ten column dataset containing three real groups, run through t-SNE three times with only the perplexity setting changed. The three groups separate every time, but how far apart they sit and how large each blob looks change completely. A measure of the gap between groups divided by the spread within them is printed on each panel. It reads 4.1, 8.6 and 39.0 across the three, against a true value of 5.9 in the original ten columns. The grouping can be trusted. The distances cannot.</desc>
<text x="340" y="22" text-anchor="middle" font-size="11.5" fill="var(--h-space)">One dataset, three real groups, ten columns. Only one setting changed between these pictures.</text>
<rect x="5" y="66" width="204" height="176" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="107" y="44" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">perplexity 2</text>
<text x="107" y="59" text-anchor="middle" font-size="10.4" font-weight="600" fill="var(--h-cherry)">gap / spread = 4.1</text>
<circle cx="76.1" cy="151.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="66.9" cy="187.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="66.0" cy="167.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="52.4" cy="185.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="67.9" cy="154.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="44.1" cy="170.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="48.7" cy="159.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="86.4" cy="181.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="60.2" cy="139.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="76.8" cy="156.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="46.5" cy="196.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="88.2" cy="183.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="62.3" cy="139.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="50.0" cy="186.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="73.3" cy="170.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="79.2" cy="157.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="36.6" cy="172.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="60.4" cy="156.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="63.0" cy="161.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="59.9" cy="153.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="55.2" cy="166.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="45.4" cy="172.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="62.3" cy="165.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="62.7" cy="163.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="45.4" cy="198.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="66.0" cy="158.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="70.8" cy="172.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="85.4" cy="181.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="72.5" cy="174.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="68.5" cy="190.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="65.6" cy="162.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="50.9" cy="172.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="63.9" cy="190.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="86.6" cy="178.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="33.8" cy="149.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="55.7" cy="185.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="47.9" cy="175.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="33.0" cy="148.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="75.5" cy="158.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="68.1" cy="139.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="62.6" cy="192.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="70.0" cy="171.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="48.3" cy="173.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="66.5" cy="189.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="61.4" cy="160.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="37.3" cy="171.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="76.3" cy="149.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="69.4" cy="175.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="48.1" cy="159.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="52.7" cy="188.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="67.0" cy="156.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="47.0" cy="195.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="53.7" cy="168.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="66.1" cy="139.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="53.0" cy="164.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="55.4" cy="189.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="56.8" cy="165.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="64.9" cy="139.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="75.5" cy="154.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="53.8" cy="187.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="165.4" cy="98.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="105.8" cy="112.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="145.5" cy="115.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="151.2" cy="102.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="122.9" cy="97.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="119.2" cy="79.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="153.9" cy="99.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="132.6" cy="99.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="147.7" cy="120.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="91.3" cy="117.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="143.5" cy="113.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="130.2" cy="115.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="112.1" cy="96.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="156.5" cy="98.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="127.0" cy="90.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="107.5" cy="109.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="106.8" cy="115.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="130.9" cy="90.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="147.4" cy="107.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="147.5" cy="115.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="119.9" cy="79.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="113.3" cy="128.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="154.6" cy="98.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="130.7" cy="98.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="113.0" cy="130.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="112.4" cy="127.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="149.8" cy="106.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="144.0" cy="117.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="146.6" cy="107.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="148.7" cy="122.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="114.3" cy="93.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="166.3" cy="98.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="150.9" cy="125.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="90.6" cy="118.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="110.9" cy="125.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="92.2" cy="104.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="103.4" cy="110.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="129.5" cy="114.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="152.9" cy="128.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="128.0" cy="113.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="142.8" cy="101.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="154.2" cy="94.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="128.1" cy="87.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="126.7" cy="101.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="115.8" cy="128.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="112.7" cy="90.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="141.8" cy="112.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="91.5" cy="104.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="153.4" cy="129.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="143.8" cy="103.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="153.9" cy="93.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="110.7" cy="93.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="103.6" cy="114.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="109.4" cy="112.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="107.1" cy="111.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="128.4" cy="90.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="127.5" cy="95.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="124.7" cy="97.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="126.9" cy="97.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="112.6" cy="93.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="152.8" cy="175.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="165.2" cy="180.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="135.4" cy="228.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="125.3" cy="199.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="130.2" cy="202.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="181.0" cy="199.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="120.6" cy="195.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="144.2" cy="196.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="139.8" cy="157.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="174.7" cy="183.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="166.6" cy="192.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="120.8" cy="199.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="125.9" cy="176.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="119.9" cy="175.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="160.9" cy="189.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="172.6" cy="183.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="127.5" cy="178.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="134.4" cy="229.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="180.5" cy="199.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="165.7" cy="182.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.6" cy="179.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="160.8" cy="200.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="126.9" cy="201.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="133.4" cy="159.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="123.7" cy="179.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="118.5" cy="198.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.7" cy="183.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="168.3" cy="187.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="114.9" cy="177.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="157.7" cy="179.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="166.4" cy="184.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="154.0" cy="176.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="132.6" cy="160.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="120.0" cy="177.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="128.0" cy="204.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="143.2" cy="221.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="126.5" cy="197.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.6" cy="185.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="170.4" cy="192.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.7" cy="195.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="143.0" cy="157.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.8" cy="180.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="172.3" cy="181.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="136.6" cy="227.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.2" cy="177.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.5" cy="222.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.4" cy="188.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="113.9" cy="177.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="168.4" cy="191.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="128.0" cy="202.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="145.4" cy="196.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="166.8" cy="185.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="125.7" cy="177.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="162.2" cy="188.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="140.9" cy="157.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="156.7" cy="178.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="143.8" cy="200.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="143.9" cy="202.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="161.0" cy="199.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="120.4" cy="201.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<rect x="230" y="66" width="204" height="176" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="332" y="44" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">perplexity 10</text>
<text x="332" y="59" text-anchor="middle" font-size="10.4" font-weight="600" fill="var(--h-cherry)">gap / spread = 8.6</text>
<circle cx="320.6" cy="200.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="316.9" cy="226.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="321.1" cy="214.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="311.8" cy="220.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="308.8" cy="204.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="326.0" cy="206.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="327.6" cy="192.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="312.6" cy="191.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="298.7" cy="209.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="310.4" cy="199.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="302.0" cy="218.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.4" cy="191.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="301.4" cy="206.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="308.6" cy="221.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="327.6" cy="212.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.6" cy="195.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="330.3" cy="202.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="318.8" cy="207.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="315.1" cy="209.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="318.6" cy="204.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="316.1" cy="212.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="329.0" cy="205.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="319.5" cy="217.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="318.2" cy="211.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="298.2" cy="217.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="310.0" cy="208.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="325.1" cy="216.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="313.7" cy="192.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="326.2" cy="219.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="324.3" cy="225.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="312.1" cy="212.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="313.0" cy="217.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="318.1" cy="192.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="315.2" cy="188.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="304.3" cy="228.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="311.9" cy="224.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="333.6" cy="210.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="304.3" cy="229.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="308.0" cy="199.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="302.6" cy="199.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="323.0" cy="191.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="323.2" cy="215.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="332.2" cy="208.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="317.9" cy="224.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="314.1" cy="207.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="328.7" cy="201.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="322.9" cy="201.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="328.6" cy="217.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="328.6" cy="191.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="307.1" cy="219.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="307.6" cy="207.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="301.7" cy="219.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="335.6" cy="205.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="301.6" cy="201.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="326.4" cy="197.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="307.0" cy="214.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="315.0" cy="213.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="300.7" cy="202.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="314.6" cy="201.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.5" cy="218.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="286.3" cy="86.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="264.6" cy="105.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="275.3" cy="90.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="290.4" cy="92.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="271.4" cy="99.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="258.3" cy="88.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="291.3" cy="88.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="282.7" cy="80.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="273.2" cy="86.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="271.3" cy="116.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="284.1" cy="102.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="280.9" cy="92.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="254.8" cy="99.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="292.7" cy="86.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="265.2" cy="91.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="261.5" cy="102.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="268.7" cy="105.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="265.3" cy="97.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="286.6" cy="96.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="273.2" cy="92.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="259.1" cy="88.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="278.1" cy="108.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="290.5" cy="86.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="279.9" cy="81.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="279.5" cy="110.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="275.4" cy="108.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="288.7" cy="94.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="277.6" cy="89.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="286.0" cy="98.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="272.5" cy="84.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="256.6" cy="92.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="284.9" cy="86.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="254.7" cy="111.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="272.6" cy="117.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="272.0" cy="108.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="263.5" cy="114.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="259.2" cy="106.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="280.2" cy="94.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="253.7" cy="107.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="280.8" cy="96.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="295.3" cy="97.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="289.6" cy="81.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="263.6" cy="89.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="278.1" cy="99.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="280.9" cy="106.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="258.2" cy="95.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="285.1" cy="104.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="263.5" cy="115.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="252.3" cy="106.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="292.9" cy="97.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="289.4" cy="79.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="253.1" cy="95.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="264.5" cy="108.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="266.2" cy="101.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="265.0" cy="103.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="266.3" cy="93.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="270.3" cy="94.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="272.7" cy="98.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="275.0" cy="96.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="255.1" cy="95.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="406.3" cy="106.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="368.8" cy="117.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="378.2" cy="102.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="390.5" cy="110.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="383.8" cy="114.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="387.8" cy="104.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="394.2" cy="116.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="384.4" cy="121.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="377.9" cy="115.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="375.7" cy="130.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="394.6" cy="130.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="392.8" cy="113.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="403.2" cy="116.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="405.2" cy="122.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="385.1" cy="127.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="378.2" cy="128.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="399.5" cy="117.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="379.7" cy="102.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="389.0" cy="104.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="371.4" cy="118.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="398.1" cy="109.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="390.2" cy="131.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="387.9" cy="112.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="409.5" cy="125.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="406.8" cy="115.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="392.2" cy="136.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="397.1" cy="114.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="394.5" cy="125.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="411.0" cy="118.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="393.5" cy="120.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="373.2" cy="120.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="403.2" cy="108.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="410.3" cy="125.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="405.1" cy="120.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="383.2" cy="111.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="371.6" cy="109.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="392.6" cy="109.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="381.8" cy="96.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="400.1" cy="127.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="384.7" cy="118.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="374.6" cy="111.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="397.5" cy="110.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="374.2" cy="127.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="376.5" cy="102.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="398.4" cy="105.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="372.8" cy="108.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="384.9" cy="95.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="411.7" cy="117.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="396.7" cy="128.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="386.1" cy="113.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="386.2" cy="122.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="390.7" cy="125.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="403.0" cy="117.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="387.0" cy="127.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="375.7" cy="115.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="392.0" cy="121.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="381.0" cy="122.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="378.5" cy="124.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="390.2" cy="130.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="387.5" cy="136.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<rect x="455" y="66" width="204" height="176" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="557" y="44" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">perplexity 50</text>
<text x="557" y="59" text-anchor="middle" font-size="10.4" font-weight="600" fill="var(--h-cherry)">gap / spread = 39.0</text>
<circle cx="615.4" cy="224.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="610.6" cy="226.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="617.2" cy="223.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="613.4" cy="224.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.5" cy="217.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="615.6" cy="220.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="610.7" cy="225.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="613.4" cy="220.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.0" cy="227.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.6" cy="220.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="616.1" cy="225.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="613.8" cy="217.4" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.1" cy="224.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.2" cy="226.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="616.0" cy="226.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.6" cy="218.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="616.4" cy="219.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="617.0" cy="224.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.0" cy="223.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="618.4" cy="222.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.0" cy="224.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.5" cy="221.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="617.8" cy="222.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="615.1" cy="223.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.6" cy="229.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.4" cy="222.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="616.2" cy="224.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.2" cy="220.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="618.4" cy="226.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="620.1" cy="225.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="610.1" cy="224.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.3" cy="223.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="611.0" cy="223.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="608.4" cy="218.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.7" cy="222.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="609.1" cy="222.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="618.3" cy="221.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="615.4" cy="220.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="611.2" cy="219.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="611.9" cy="221.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="609.7" cy="225.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="616.9" cy="223.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="613.6" cy="221.7" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="611.7" cy="225.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="613.9" cy="221.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="615.8" cy="220.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="616.9" cy="225.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="618.6" cy="223.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="610.6" cy="228.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.5" cy="223.8" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.1" cy="220.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="615.2" cy="226.6" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="611.1" cy="222.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="613.4" cy="223.5" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="613.2" cy="225.1" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="610.1" cy="220.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.9" cy="225.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.8" cy="225.3" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="614.5" cy="223.2" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.7" cy="222.9" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="498.4" cy="162.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="500.6" cy="165.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.2" cy="165.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.2" cy="161.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="500.2" cy="168.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="497.1" cy="169.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.5" cy="161.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="500.1" cy="161.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="499.6" cy="163.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="501.1" cy="164.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.4" cy="165.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="497.0" cy="162.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="503.1" cy="168.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.1" cy="161.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="499.8" cy="168.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="502.2" cy="166.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="501.1" cy="163.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="502.2" cy="166.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.8" cy="164.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.2" cy="165.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.7" cy="168.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="497.3" cy="167.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.1" cy="161.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.9" cy="165.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.6" cy="168.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="500.0" cy="166.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="493.9" cy="162.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="494.9" cy="164.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.1" cy="166.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.4" cy="162.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.9" cy="168.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="499.9" cy="163.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="504.0" cy="170.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.3" cy="162.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="503.0" cy="165.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="502.4" cy="164.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="499.0" cy="164.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="497.8" cy="164.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="497.5" cy="167.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="497.0" cy="163.7" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.2" cy="160.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="499.7" cy="161.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.7" cy="168.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.1" cy="165.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.7" cy="168.8" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="501.2" cy="169.3" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="494.8" cy="167.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="503.1" cy="164.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.2" cy="168.9" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.4" cy="163.4" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="501.6" cy="161.2" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="500.7" cy="169.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="502.6" cy="163.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="502.6" cy="164.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="500.2" cy="164.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.8" cy="167.1" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.1" cy="166.6" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.2" cy="166.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="498.0" cy="165.0" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="499.4" cy="168.5" r="2.6" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="588.8" cy="90.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="594.0" cy="85.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="595.2" cy="84.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="592.3" cy="84.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.8" cy="82.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="593.6" cy="82.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="591.2" cy="85.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="588.0" cy="82.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="589.5" cy="87.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.7" cy="79.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.3" cy="81.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="591.0" cy="83.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.7" cy="86.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="586.8" cy="87.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="586.9" cy="83.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.2" cy="81.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="589.5" cy="84.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="595.0" cy="84.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="593.8" cy="81.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="592.4" cy="85.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="589.2" cy="84.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="589.7" cy="81.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="591.3" cy="84.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="588.8" cy="89.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="586.2" cy="86.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="591.7" cy="79.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.8" cy="84.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.0" cy="83.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.2" cy="88.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="591.3" cy="83.7" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="591.5" cy="84.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.1" cy="87.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="588.8" cy="89.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="588.1" cy="86.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="593.4" cy="83.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="593.4" cy="87.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="592.0" cy="86.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="595.0" cy="85.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.3" cy="84.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="588.2" cy="83.1" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="591.3" cy="88.3" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.2" cy="85.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="586.5" cy="83.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="594.4" cy="83.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="592.4" cy="79.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="593.7" cy="85.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="588.5" cy="79.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="586.6" cy="88.5" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.9" cy="83.9" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.8" cy="85.0" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.0" cy="84.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="589.6" cy="83.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="588.3" cy="86.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="587.6" cy="82.4" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="591.2" cy="88.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.2" cy="85.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="589.9" cy="80.6" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="589.3" cy="80.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.2" cy="81.2" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="593.2" cy="79.8" r="2.6" fill="var(--h-graphite)" opacity="0.85"/>
<text x="340" y="288" text-anchor="middle" font-size="12" fill="var(--h-graphite)">In the original ten columns that ratio is 5.9. Read the groups. Do not read the gaps.</text>
</svg>

Same data, three real groups, ten columns. Only the perplexity setting changed.
The groups show up every time, which is the good news. Now look at the gap
between the groups relative to their spread: it reads 4.1, then 8.6, then 39.0,
against a true value of **5.9** in the original columns. The last panel has
inflated the separation nearly sevenfold, and nothing on the plot tells you so.

So the rules are narrow and worth memorising.

| | Allowed |
|---|---|
| Seeing whether groups exist | Yes, this is what it is for |
| Judging how far apart two groups are | No, that is a setting, not a finding |
| Judging how big a group is | No, blob size is not cluster size |
| Clustering on the two output columns | **No** |
| Feeding the output to a model | **No** |
| Reducing before PCA or instead of PCA for preprocessing | **No** |

```python
from sklearn.manifold import TSNE

embedding = TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(X_scaled)
```

Try two or three perplexity values and only trust the structure that survives
all of them. UMAP, from the separate `umap-learn` package, is faster and
preserves large-scale structure better, and every warning in this section still
applies to it.

## When not to reduce

Reduction is a cost as well as a saving. You lose interpretable column names,
you add a step that can leak, and you throw away some variation on purpose.

Skip it when:

- You have a dozen columns and plenty of rows. There is nothing to fix.
- Your model works and somebody needs to understand it. Coefficients on real
  columns beat coefficients on PC3.
- You are using tree-based models and have not measured a benefit.
- Your columns are already uncorrelated. PCA will return them to you rotated
  and no smaller, and the scree plot will decline in an almost straight line.

Reach for it when you have many columns relative to rows, when your columns are
visibly measuring overlapping things, when a distance-based method is
underperforming, or when you need to see your data in two dimensions.
## Common errors

??? failure "PC1 explains 99 per cent of the variance"
    Almost always unscaled data, and PC1 is your largest-unit column wearing a
    disguise. Print `X.std(axis=0)` and look at the spread of those numbers. If
    one is orders of magnitude bigger than the rest, scale and run it again.

??? failure "My test score got worse after adding PCA"
    Reasonable and common. PCA discards variation, and some of what it
    discarded was useful to your model. Compare against the same pipeline
    without PCA before keeping it. If the model is tree-based, expect this.

??? failure "The scree plot declines in a straight line with no corner"
    Your columns are not redundant, so there is nothing for PCA to compress.
    This is a real answer. Keep your original columns.

??? failure "My t-SNE plot shows four beautiful clusters"
    Run it again at two other perplexity values. Then cluster the original
    scaled columns, not the t-SNE output, and check whether the same grouping
    appears. The Clustering page's stability check applies here exactly as
    written.

??? failure "The loadings flipped sign when I re-ran it"
    Expected. A component and its negative are the same direction. Fix a
    convention yourself if you need to report it, for example forcing the
    largest weight in each component to be positive.

??? failure "I cannot work out what PC2 means"
    Frequently there is nothing to work out. Components are built to capture
    variance, not to be meaningful. Report what the component is made of rather
    than inventing a name for it.

## Check yourself

Use any table with eight or more numeric columns.

1. Print the standard deviation of each column. Predict which one would
   dominate an unscaled PCA, then run one and check whether you were right.
2. Scale, run PCA with all components, and plot the scree and cumulative
   curves. Write down how many components reach 90 per cent.
3. Print the loadings for the first two components. Write one sentence
   describing PC1 using only the columns with large weights. If you cannot,
   write that down instead, because that is the honest result.
4. Build two pipelines that differ only by a PCA step and compare their test
   scores. Note which direction it moved.
5. Reduce to two dimensions, plot it, and colour the points by a cluster label
   from the previous page. Decide whether the picture supports the clustering
   or argues against it.

You are done when you can say how many components you kept, why that number,
what the first one is made of, and whether keeping them helped or cost you.

## Quick reference

| Task | Code |
|---|---|
| Scale then reduce | `make_pipeline(StandardScaler(), PCA(n_components=0.9))` |
| Variance per component | `pca.explained_variance_ratio_` |
| Running total | `pca.explained_variance_ratio_.cumsum()` |
| How many were kept | `pca.n_components_` |
| The recipes | `pca.components_` |
| Project new rows | `pca.transform(X_new)` |
| Back to original space | `pca.inverse_transform(X_small)` |
| Two dimensions for a plot only | `TSNE(n_components=2, perplexity=30, random_state=0)` |

## Questions to sit with

1. In two hundred columns the farthest pair of points was only 1.4 times
   further apart than the closest pair. Distance underpins clustering, nearest
   neighbours and anomaly detection. What does that tell you about which of
   those you should trust on a wide table, and what would you do instead?
2. PCA keeps the directions where the data varies most, and it has never seen
   your target column. Describe a situation where the direction that matters
   most is one of the ones it throws away.
3. Reducing to components costs you the ability to say "this prediction is
   driven by income". When is that trade worth making, and who has to agree to
   it?
4. The same t-SNE data gave gaps of 4.1, 8.6 and 39.0 depending on one setting.
   Plots like these appear in published papers. What should a reader be able to
   see on the figure before they are entitled to believe its spacing?
5. This is the last page of the trimester. Of everything in it, the step that
   changes results most is still preparing the data. Why do you think the
   models get the attention instead, and what will you do differently on your
   next project because of it?

## Where to go next

That is the end of the first trimester. Three directions from here, and they
are worth taking in this order.

<div class="grid cards" markdown>

-   :material-hammer-wrench: **Put it to work**

    ---

    The projects are where all of this stops being reading. Pick up the current
    one, or go back and improve an earlier one now that you know more than you
    did when you submitted it.

    [Projects](../projects/index.md)

-   :material-map-marker-path: **See what is coming**

    ---

    Trimester two is Machine Learning Engineer: neural networks, computer
    vision, and training models properly. The roadmap shows how it builds on
    what you just finished.

    [Roadmap](../roadmap.md)

-   :material-bookmark-multiple-outline: **Go back over it**

    ---

    Seven pages, and the ones worth rereading are rarely the ones you found
    hardest the first time. Classification and Bias, Variance and Tuning age
    the best.

    [Classic models](index.md)

</div>

Worth your time: the
[scikit-learn decomposition guide](https://scikit-learn.org/stable/modules/decomposition.html)
covers the variants of PCA you will eventually need, and
[How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)
is an interactive article that lets you move the settings yourself and watch
the picture lie to you. Thirty minutes there is worth more than any paragraph
on this page.
