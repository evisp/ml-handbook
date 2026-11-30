# Clustering

<span class="badge badge--time">95 min</span>
<span class="badge badge--level">Classic models</span>
<span class="badge">Needs: Unsupervised Learning</span>

Finding groups in data that came with no groups marked on it. By the end of this
page you can run k-means and a Gaussian mixture, choose how many clusters to
ask for, and show somebody evidence that the groups you found are not an
accident.

## Why this matters

Clustering is the first thing most people reach for when they have a table and
no target column, and it is the easiest result in machine learning to get wrong
while feeling good about it. The previous page showed k-means carving confident
groups out of pure noise. Nothing in the output told you they were noise.

So this page spends as much time on checking a clustering as on producing one.
The producing part takes four lines of code. The checking part is the job.

## What clustering actually asks

Every clustering algorithm answers one question: which rows are similar to each
other. They differ in how they define similar, and in what shape of group they
are willing to find.

Almost all of them define similar as close, using straight-line distance between
two rows treated as points in space. Two customers are similar when the distance
between their rows is small.

That sounds harmless. It hides a decision you have to make before you run
anything.

## Scaling is not advice here, it is the whole result

Distance adds up differences across every column. If one column is measured in
thousands and another in single digits, the thousands column supplies almost all
of the distance and the other columns might as well not be in the table.

Here is the same 108 customers clustered twice. Each has a tenure in months and
a monthly charge. The real groups in this data differ only in tenure. The
charges overlap completely across groups, so they carry no information about
which group a customer belongs to.

<svg viewBox="0 0 680 274" role="img" aria-labelledby="c1-title c1-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="c1-title">The same customers clustered before and after scaling</title>
<desc id="c1-desc">The points are identical in both panels. On raw values the groups are horizontal bands decided entirely by total charges, because that column runs to eight thousand while tenure runs to seventy two. After standardising both columns the clustering recovers the three real groups, which are separated by tenure.</desc>
<text x="145" y="24" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-graphite)">clustered on raw values</text>
<rect x="10" y="32" width="270" height="170" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="535" y="24" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--h-cherry)">clustered after standardising</text>
<rect x="400" y="32" width="270" height="170" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<circle cx="39.6" cy="154.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="70.1" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="56.7" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="77.3" cy="110.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="81.5" cy="133.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="65.6" cy="126.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="46.9" cy="112.2" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="38.3" cy="128.6" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="70.6" cy="115.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="52.3" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="60.0" cy="136.2" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="61.7" cy="134.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="52.7" cy="128.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="92.5" cy="116.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="62.0" cy="94.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="92.4" cy="124.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="48.7" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="34.9" cy="129.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="70.1" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="43.4" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="70.0" cy="134.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="52.7" cy="101.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="62.8" cy="107.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="51.9" cy="74.7" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="83.9" cy="116.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="51.6" cy="93.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="67.0" cy="151.1" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="51.4" cy="82.6" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="57.5" cy="127.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="62.6" cy="118.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="59.0" cy="180.3" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="88.0" cy="110.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="44.6" cy="84.9" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="64.2" cy="116.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="76.4" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="68.2" cy="65.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="180.7" cy="150.5" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="136.4" cy="91.6" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="116.8" cy="125.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="166.4" cy="82.8" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="154.6" cy="179.1" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="183.9" cy="98.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="157.7" cy="100.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="116.6" cy="164.0" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="124.9" cy="54.1" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="131.3" cy="124.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="140.8" cy="98.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="153.3" cy="108.2" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="124.1" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="147.8" cy="108.2" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="165.3" cy="120.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="134.9" cy="103.6" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="119.3" cy="151.1" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="128.4" cy="107.6" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="179.6" cy="92.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="163.9" cy="109.2" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="149.6" cy="131.7" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="140.4" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="125.1" cy="159.2" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="158.8" cy="95.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="163.9" cy="66.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="140.0" cy="82.4" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="177.3" cy="117.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="163.0" cy="122.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="118.3" cy="113.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="131.4" cy="113.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="137.3" cy="106.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="109.7" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="167.5" cy="128.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="130.0" cy="116.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="156.2" cy="103.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="151.6" cy="181.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="212.3" cy="73.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="234.9" cy="166.9" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="216.6" cy="164.5" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="214.1" cy="78.3" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="227.3" cy="79.9" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="234.1" cy="166.8" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="220.1" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="218.1" cy="151.9" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="251.7" cy="114.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="230.8" cy="68.1" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="201.3" cy="103.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="213.2" cy="163.8" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="217.2" cy="78.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="228.6" cy="178.3" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="212.2" cy="66.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="248.2" cy="153.5" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="264.0" cy="129.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="210.8" cy="121.6" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="246.8" cy="63.1" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="248.3" cy="131.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="221.5" cy="165.8" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="229.7" cy="137.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="235.1" cy="159.4" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="222.2" cy="146.5" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="210.6" cy="156.7" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="213.7" cy="156.7" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="240.6" cy="113.7" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="208.6" cy="99.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="235.8" cy="68.1" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="227.7" cy="124.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="219.3" cy="112.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="239.3" cy="111.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="226.6" cy="98.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="232.5" cy="108.7" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="215.2" cy="110.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="214.1" cy="145.3" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="429.6" cy="154.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="460.1" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="446.7" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="467.3" cy="110.4" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="471.5" cy="133.5" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="455.6" cy="126.4" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="436.9" cy="112.2" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="428.3" cy="128.6" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="460.6" cy="115.1" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="442.3" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="450.0" cy="136.2" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="451.7" cy="134.1" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="442.7" cy="128.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="482.5" cy="116.3" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="452.0" cy="94.9" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="482.4" cy="124.3" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="438.7" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="424.9" cy="129.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="460.1" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="433.4" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="460.0" cy="134.1" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="442.7" cy="101.9" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="452.8" cy="107.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="441.9" cy="74.7" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="473.9" cy="116.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="441.6" cy="93.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="457.0" cy="151.1" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="441.4" cy="82.6" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="447.5" cy="127.8" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="452.6" cy="118.1" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="449.0" cy="180.3" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="478.0" cy="110.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="434.6" cy="84.9" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="454.2" cy="116.4" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="466.4" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="458.2" cy="65.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="570.7" cy="150.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="526.4" cy="91.6" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="506.8" cy="125.8" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="556.4" cy="82.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="544.6" cy="179.1" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="573.9" cy="98.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="547.7" cy="100.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="506.6" cy="164.0" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="514.9" cy="54.1" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="521.3" cy="124.9" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="530.8" cy="98.3" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="543.3" cy="108.2" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="514.1" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="537.8" cy="108.2" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="555.3" cy="120.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="524.9" cy="103.6" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="509.3" cy="151.1" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="518.4" cy="107.6" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="569.6" cy="92.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="553.9" cy="109.2" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="539.6" cy="131.7" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="530.4" cy="182.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="515.1" cy="159.2" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="548.8" cy="95.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="553.9" cy="66.0" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="530.0" cy="82.4" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="567.3" cy="117.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="553.0" cy="122.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="508.3" cy="113.1" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="521.4" cy="113.4" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="527.3" cy="106.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="499.7" cy="51.5" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="557.5" cy="128.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="520.0" cy="116.9" r="3.2" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="546.2" cy="103.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="541.6" cy="181.6" r="3.2" fill="var(--h-graphite)" opacity="0.88"/>
<circle cx="602.3" cy="73.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="624.9" cy="166.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="606.6" cy="164.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="604.1" cy="78.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="617.3" cy="79.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="624.1" cy="166.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="610.1" cy="51.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="608.1" cy="151.9" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="641.7" cy="114.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="620.8" cy="68.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="591.3" cy="103.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="603.2" cy="163.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="607.2" cy="78.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="618.6" cy="178.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="602.2" cy="66.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="638.2" cy="153.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="654.0" cy="129.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="600.8" cy="121.6" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="636.8" cy="63.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="638.3" cy="131.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="611.5" cy="165.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="619.7" cy="137.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="625.1" cy="159.4" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="612.2" cy="146.5" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="600.6" cy="156.7" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="603.7" cy="156.7" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="630.6" cy="113.7" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="598.6" cy="99.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="625.8" cy="68.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="617.7" cy="124.0" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="609.3" cy="112.8" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="629.3" cy="111.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="616.6" cy="98.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="622.5" cy="108.7" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="605.2" cy="110.1" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="604.1" cy="145.3" r="3.2" fill="var(--h-cyan)" opacity="0.88"/>
<text x="145" y="220" text-anchor="middle" font-size="10.5" fill="var(--h-space)">tenure along the bottom, total charges up the side</text>
<text x="535" y="220" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--h-cherry)">the same points, in the same places</text>
<text x="340" y="248" text-anchor="middle" font-size="12" fill="var(--h-graphite)">Total charges runs to 8000 and tenure runs to 72, so on raw values almost all of the distance is euros.</text>
<text x="340" y="266" text-anchor="middle" font-size="12" fill="var(--h-graphite)">The left panel found bands of spending. The three real groups differ by tenure, and it never saw them.</text>
</svg>

On the left, raw columns. k-means found three groups stacked by charge, because
charge runs to thousands and tenure runs to sixty. It read the uninformative
column and ignored the informative one. On the right, both columns standardised
first. The real groups come back.

**55 of the 108 customers changed group between those two pictures.** Half the
result. One line of code.

```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline

model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=0))
labels = model.fit_predict(X)
```

!!! warning "The single most common clustering mistake"
    Running k-means on raw columns with different units. There is no warning,
    no error, and the output looks exactly as convincing as a correct result.
    Scale first, every time, unless every column is already in the same unit
    and you want the differences in units to count.

!!! ml "ML connection"
    The Data Preprocessing page said scaling matters for distance-based
    methods. Trees did not care, linear models cared a little, k-nearest
    neighbours cared a lot. Clustering is the extreme end of that list,
    because distance is not one input to the method. Distance is the entire
    method.

One more thing to decide before you run anything: which columns go in. Distance
is computed over whatever you hand it, so an ID column, a row number, or a date
stored as a large integer will quietly dominate the result. Drop them.

## k-means, the algorithm

k-means is worth understanding properly, because it is four steps long and
because every one of its weaknesses follows directly from those four steps.

You tell it how many groups to find. Call that k. It then does this.

<svg viewBox="0 0 680 254" role="img" aria-labelledby="c2-title c2-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="c2-title">The k-means loop</title>
<desc id="c2-desc">Drop three centroids, assign every point to the nearest one, move each centroid to the mean of the points assigned to it, and repeat until nothing moves.</desc>
<defs><marker id="c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="var(--h-steel)"/></marker></defs>
<rect x="5" y="40" width="152" height="138" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="81" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">1. drop k centroids</text>
<text x="81" y="36" text-anchor="middle" font-size="9.5" fill="var(--h-space)">anywhere, but cleverly</text>
<circle cx="57.4" cy="70.9" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="39.6" cy="93.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="52.7" cy="66.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="53.3" cy="96.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="39.9" cy="84.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="59.5" cy="84.4" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="44.6" cy="86.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="50.6" cy="91.9" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="48.7" cy="81.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="67.3" cy="84.9" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="59.7" cy="94.7" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="58.4" cy="82.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="42.6" cy="84.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="58.9" cy="87.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="60.4" cy="68.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="67.1" cy="67.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="34.3" cy="80.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="41.0" cy="74.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="49.6" cy="82.0" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="54.0" cy="90.3" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="49.9" cy="91.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="72.4" cy="88.9" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="49.0" cy="102.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="32.0" cy="92.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="57.8" cy="76.4" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="52.0" cy="90.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="129.6" cy="92.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="98.9" cy="76.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="97.3" cy="79.1" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="119.6" cy="82.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="113.2" cy="81.4" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="101.0" cy="114.1" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="94.8" cy="81.9" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="90.0" cy="87.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="111.0" cy="68.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="93.1" cy="87.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="111.2" cy="76.4" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="92.9" cy="62.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="99.3" cy="70.7" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="106.3" cy="77.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="127.6" cy="74.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="110.1" cy="92.1" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="101.1" cy="96.4" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="131.6" cy="97.7" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="79.2" cy="65.0" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="123.2" cy="85.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="118.2" cy="90.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="102.0" cy="76.7" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="113.1" cy="86.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="127.2" cy="74.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="110.2" cy="93.9" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="110.2" cy="85.1" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="80.5" cy="129.7" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="74.8" cy="135.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="90.5" cy="134.3" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="107.7" cy="155.9" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="80.7" cy="150.1" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="80.6" cy="112.1" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="62.6" cy="141.0" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="88.9" cy="137.0" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="91.8" cy="154.0" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="92.5" cy="147.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="67.4" cy="132.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="86.8" cy="145.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="71.9" cy="140.1" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="81.2" cy="139.8" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="69.7" cy="161.9" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="96.3" cy="136.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="67.0" cy="154.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="73.3" cy="142.3" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="56.8" cy="123.6" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="86.1" cy="141.4" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="85.2" cy="135.7" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="93.4" cy="136.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="95.7" cy="122.2" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="77.6" cy="142.7" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="71.1" cy="140.5" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="72.9" cy="138.0" r="2.7" fill="var(--h-graphite)" opacity="0.45"/>
<circle cx="53.8" cy="121.2" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="50.3" y1="121.2" x2="57.3" y2="121.2" stroke="var(--h-cherry)" stroke-width="1.8"/>
<line x1="53.8" y1="117.7" x2="53.8" y2="124.7" stroke="var(--h-cherry)" stroke-width="1.8"/>
<circle cx="75.6" cy="102.9" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cyan)" stroke-width="2.4"/>
<line x1="72.1" y1="102.9" x2="79.1" y2="102.9" stroke="var(--h-cyan)" stroke-width="1.8"/>
<line x1="75.6" y1="99.4" x2="75.6" y2="106.4" stroke="var(--h-cyan)" stroke-width="1.8"/>
<circle cx="97.3" cy="116.3" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-graphite)" stroke-width="2.4"/>
<line x1="93.8" y1="116.3" x2="100.8" y2="116.3" stroke="var(--h-graphite)" stroke-width="1.8"/>
<line x1="97.3" y1="112.8" x2="97.3" y2="119.8" stroke="var(--h-graphite)" stroke-width="1.8"/>
<line x1="161" y1="109" x2="171" y2="109" stroke="var(--h-steel)" stroke-width="2" marker-end="url(#c2)"/>
<rect x="175" y="40" width="152" height="138" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="251" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">2. assign each point</text>
<text x="251" y="36" text-anchor="middle" font-size="9.5" fill="var(--h-space)">to the nearest one</text>
<circle cx="227.4" cy="70.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="209.6" cy="93.5" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="222.7" cy="66.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="223.3" cy="96.2" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="209.9" cy="84.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="229.5" cy="84.4" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="214.6" cy="86.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="220.6" cy="91.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="218.7" cy="81.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="237.3" cy="84.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="229.7" cy="94.7" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="228.4" cy="82.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="212.6" cy="84.5" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="228.9" cy="87.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="230.4" cy="68.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="237.1" cy="67.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="204.3" cy="80.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="211.0" cy="74.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="219.6" cy="82.0" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="224.0" cy="90.3" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="219.9" cy="91.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="242.4" cy="88.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="219.0" cy="102.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="202.0" cy="92.8" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="227.8" cy="76.4" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="222.0" cy="90.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="299.6" cy="92.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="268.9" cy="76.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="267.3" cy="79.1" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="289.6" cy="82.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="283.2" cy="81.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="271.0" cy="114.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="264.8" cy="81.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="260.0" cy="87.5" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="281.0" cy="68.2" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="263.1" cy="87.2" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="281.2" cy="76.4" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="262.9" cy="62.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="269.3" cy="70.7" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="276.3" cy="77.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="297.6" cy="74.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="280.1" cy="92.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="271.1" cy="96.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="301.6" cy="97.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="249.2" cy="65.0" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="293.2" cy="85.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="288.2" cy="90.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="272.0" cy="76.7" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="283.1" cy="86.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="297.2" cy="74.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="280.2" cy="93.9" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="280.2" cy="85.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="250.5" cy="129.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="244.8" cy="135.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="260.5" cy="134.3" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="277.7" cy="155.9" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="250.7" cy="150.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="250.6" cy="112.1" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="232.6" cy="141.0" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="258.9" cy="137.0" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="261.8" cy="154.0" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="262.5" cy="147.8" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="237.4" cy="132.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="256.8" cy="145.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="241.9" cy="140.1" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="251.2" cy="139.8" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="239.7" cy="161.9" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="266.3" cy="136.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="237.0" cy="154.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="243.3" cy="142.3" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="226.8" cy="123.6" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="256.1" cy="141.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="255.2" cy="135.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="263.4" cy="136.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="265.7" cy="122.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="247.6" cy="142.7" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="241.1" cy="140.5" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="242.9" cy="138.0" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="223.8" cy="121.2" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="220.3" y1="121.2" x2="227.3" y2="121.2" stroke="var(--h-cherry)" stroke-width="1.8"/>
<line x1="223.8" y1="117.7" x2="223.8" y2="124.7" stroke="var(--h-cherry)" stroke-width="1.8"/>
<circle cx="245.6" cy="102.9" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cyan)" stroke-width="2.4"/>
<line x1="242.1" y1="102.9" x2="249.1" y2="102.9" stroke="var(--h-cyan)" stroke-width="1.8"/>
<line x1="245.6" y1="99.4" x2="245.6" y2="106.4" stroke="var(--h-cyan)" stroke-width="1.8"/>
<circle cx="267.3" cy="116.3" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-graphite)" stroke-width="2.4"/>
<line x1="263.8" y1="116.3" x2="270.8" y2="116.3" stroke="var(--h-graphite)" stroke-width="1.8"/>
<line x1="267.3" y1="112.8" x2="267.3" y2="119.8" stroke="var(--h-graphite)" stroke-width="1.8"/>
<line x1="331" y1="109" x2="341" y2="109" stroke="var(--h-steel)" stroke-width="2" marker-end="url(#c2)"/>
<rect x="345" y="40" width="152" height="138" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="421" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">3. move each centroid</text>
<text x="421" y="36" text-anchor="middle" font-size="9.5" fill="var(--h-space)">to the mean of its points</text>
<circle cx="397.4" cy="70.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.6" cy="93.5" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="392.7" cy="66.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="393.3" cy="96.2" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.9" cy="84.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="399.5" cy="84.4" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="384.6" cy="86.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="390.6" cy="91.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="388.7" cy="81.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="407.3" cy="84.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="399.7" cy="94.7" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="398.4" cy="82.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="382.6" cy="84.5" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="398.9" cy="87.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="400.4" cy="68.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="407.1" cy="67.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="374.3" cy="80.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="381.0" cy="74.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="389.6" cy="82.0" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="394.0" cy="90.3" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="389.9" cy="91.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="412.4" cy="88.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="389.0" cy="102.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="372.0" cy="92.8" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="397.8" cy="76.4" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="392.0" cy="90.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="469.6" cy="92.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="438.9" cy="76.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="437.3" cy="79.1" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="459.6" cy="82.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="453.2" cy="81.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="441.0" cy="114.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="434.8" cy="81.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="430.0" cy="87.5" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="451.0" cy="68.2" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="433.1" cy="87.2" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="451.2" cy="76.4" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="432.9" cy="62.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="439.3" cy="70.7" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="446.3" cy="77.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="467.6" cy="74.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="450.1" cy="92.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="441.1" cy="96.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="471.6" cy="97.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="419.2" cy="65.0" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="463.2" cy="85.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="458.2" cy="90.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="442.0" cy="76.7" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="453.1" cy="86.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="467.2" cy="74.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="450.2" cy="93.9" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="450.2" cy="85.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="420.5" cy="129.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="414.8" cy="135.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="430.5" cy="134.3" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="447.7" cy="155.9" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="420.7" cy="150.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="420.6" cy="112.1" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="402.6" cy="141.0" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="428.9" cy="137.0" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="431.8" cy="154.0" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="432.5" cy="147.8" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="407.4" cy="132.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="426.8" cy="145.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="411.9" cy="140.1" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="421.2" cy="139.8" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="409.7" cy="161.9" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="436.3" cy="136.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="407.0" cy="154.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="413.3" cy="142.3" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="396.8" cy="123.6" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="426.1" cy="141.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="425.2" cy="135.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="433.4" cy="136.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="435.7" cy="122.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="417.6" cy="142.7" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="411.1" cy="140.5" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="412.9" cy="138.0" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="403.3" cy="131.4" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="399.8" y1="131.4" x2="406.8" y2="131.4" stroke="var(--h-cherry)" stroke-width="1.8"/>
<line x1="403.3" y1="127.9" x2="403.3" y2="134.9" stroke="var(--h-cherry)" stroke-width="1.8"/>
<circle cx="409.1" cy="81.4" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cyan)" stroke-width="2.4"/>
<line x1="405.6" y1="81.4" x2="412.6" y2="81.4" stroke="var(--h-cyan)" stroke-width="1.8"/>
<line x1="409.1" y1="77.9" x2="409.1" y2="84.9" stroke="var(--h-cyan)" stroke-width="1.8"/>
<circle cx="443.3" cy="114.7" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-graphite)" stroke-width="2.4"/>
<line x1="439.8" y1="114.7" x2="446.8" y2="114.7" stroke="var(--h-graphite)" stroke-width="1.8"/>
<line x1="443.3" y1="111.2" x2="443.3" y2="118.2" stroke="var(--h-graphite)" stroke-width="1.8"/>
<line x1="501" y1="109" x2="511" y2="109" stroke="var(--h-steel)" stroke-width="2" marker-end="url(#c2)"/>
<rect x="515" y="40" width="152" height="138" rx="9" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<text x="591" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--h-cherry)">4. repeat until still</text>
<text x="591" y="36" text-anchor="middle" font-size="9.5" fill="var(--h-space)">usually a dozen rounds</text>
<circle cx="567.4" cy="70.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="549.6" cy="93.5" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="562.7" cy="66.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="563.3" cy="96.2" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="549.9" cy="84.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="569.5" cy="84.4" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="554.6" cy="86.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="560.6" cy="91.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="558.7" cy="81.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="577.3" cy="84.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="569.7" cy="94.7" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="568.4" cy="82.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="552.6" cy="84.5" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="568.9" cy="87.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="570.4" cy="68.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="577.1" cy="67.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="544.3" cy="80.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="551.0" cy="74.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="559.6" cy="82.0" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="564.0" cy="90.3" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="559.9" cy="91.6" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="582.4" cy="88.9" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="559.0" cy="102.2" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="542.0" cy="92.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="567.8" cy="76.4" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="562.0" cy="90.8" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="639.6" cy="92.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="608.9" cy="76.8" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="607.3" cy="79.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="629.6" cy="82.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="623.2" cy="81.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="611.0" cy="114.1" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="604.8" cy="81.9" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="600.0" cy="87.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="621.0" cy="68.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="603.1" cy="87.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="621.2" cy="76.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="602.9" cy="62.8" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="609.3" cy="70.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="616.3" cy="77.6" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="637.6" cy="74.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="620.1" cy="92.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="611.1" cy="96.4" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="641.6" cy="97.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="589.2" cy="65.0" r="2.7" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="633.2" cy="85.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="628.2" cy="90.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="612.0" cy="76.7" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="623.1" cy="86.5" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="637.2" cy="74.2" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="620.2" cy="93.9" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="620.2" cy="85.1" r="2.7" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="590.5" cy="129.7" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="584.8" cy="135.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="600.5" cy="134.3" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="617.7" cy="155.9" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="590.7" cy="150.1" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="590.6" cy="112.1" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="572.6" cy="141.0" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="598.9" cy="137.0" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="601.8" cy="154.0" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="602.5" cy="147.8" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="577.4" cy="132.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="596.8" cy="145.5" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="581.9" cy="140.1" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="591.2" cy="139.8" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="579.7" cy="161.9" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="606.3" cy="136.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="577.0" cy="154.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="583.3" cy="142.3" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="566.8" cy="123.6" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="596.1" cy="141.4" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="595.2" cy="135.7" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="603.4" cy="136.5" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="605.7" cy="122.2" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="587.6" cy="142.7" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="581.1" cy="140.5" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="582.9" cy="138.0" r="2.7" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="591.6" cy="138.7" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="588.1" y1="138.7" x2="595.1" y2="138.7" stroke="var(--h-cherry)" stroke-width="1.8"/>
<line x1="591.6" y1="135.2" x2="591.6" y2="142.2" stroke="var(--h-cherry)" stroke-width="1.8"/>
<circle cx="563.0" cy="83.8" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cyan)" stroke-width="2.4"/>
<line x1="559.5" y1="83.8" x2="566.5" y2="83.8" stroke="var(--h-cyan)" stroke-width="1.8"/>
<line x1="563.0" y1="80.3" x2="563.0" y2="87.3" stroke="var(--h-cyan)" stroke-width="1.8"/>
<circle cx="619.7" cy="82.4" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-graphite)" stroke-width="2.4"/>
<line x1="616.2" y1="82.4" x2="623.2" y2="82.4" stroke="var(--h-graphite)" stroke-width="1.8"/>
<line x1="619.7" y1="78.9" x2="619.7" y2="85.9" stroke="var(--h-graphite)" stroke-width="1.8"/>
<polyline points="601,182 601,206 81,206 81,182" fill="none" stroke="var(--h-steel)" stroke-width="2" stroke-dasharray="5 4" marker-end="url(#c2)"/>
<text x="340" y="228" text-anchor="middle" font-size="12" fill="var(--h-graphite)">That is the whole algorithm. It always converges, and not always to the same place.</text>
</svg>

Step 2 and step 3 keep trading places until nothing changes. Each round can only
reduce the total squared distance from points to their own centroid, which is
the quantity k-means is minimising:

$$
\text{inertia} = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2
$$

where $\mu_{c(i)}$ is the centroid of the cluster that row $i$ was assigned to.
That number only goes down, so the algorithm always stops. It usually stops in
under twenty rounds.

```python
from sklearn.cluster import KMeans

km = KMeans(n_clusters=3, n_init=10, random_state=0)
labels = km.fit_predict(X_scaled)

print(km.cluster_centers_)
print(km.inertia_)
```

Three arguments are worth knowing.

| Argument | What it does | What to use |
|---|---|---|
| `n_clusters` | How many groups to find | The thing you have to decide. See below |
| `n_init` | How many random starts to try, keeping the best | `10`, or leave the default |
| `random_state` | Fixes the random starts so you get the same answer twice | Set it, always |

`n_init` exists because of something important. Step 1 drops the centroids
somewhere random, and where they land changes where the algorithm ends up. The
same data, the same k, a different seed, and you can get a genuinely different
clustering. Running it ten times and keeping the one with the lowest inertia
makes that much less likely, and does not make it impossible.

!!! tip "Why the default start is not actually random"
    scikit-learn uses `k-means++`, which places the first centroid on a random
    point and then prefers points far from the ones already chosen. Spread-out
    starting positions converge faster and to better answers than uniform
    random ones. You get this for free and almost never need to change it.

## Where k-means breaks

Those four steps assume three things about your clusters. They are round, they
are about the same size, and they are about equally dense. When a cluster is
none of those, k-means still returns an answer with no sign of distress.

<svg viewBox="0 0 680 232" role="img" aria-labelledby="c3-title c3-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="c3-title">Four shapes k-means gets wrong</title>
<desc id="c3-desc">Real k-means results on four datasets. Long thin parallel bands get cut across instead of separated. One large group next to two small ones gets split while the small ones are merged. A tight group beside a loose one has part of the loose one absorbed into it. Two interlocking crescent shapes cannot be separated by a straight boundary, so each cluster takes half of both.</desc>
<rect x="5" y="30" width="152" height="132" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="81" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">elongated clusters</text>
<circle cx="120.1" cy="87.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="19.9" cy="90.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="84.7" cy="84.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="63.2" cy="91.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="65.7" cy="87.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="70.9" cy="91.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="31.6" cy="85.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="70.6" cy="88.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="56.8" cy="89.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="148.0" cy="92.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="80.5" cy="84.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="67.9" cy="86.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="69.5" cy="86.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="61.1" cy="85.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="52.6" cy="87.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="67.1" cy="90.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="86.1" cy="90.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="70.4" cy="90.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="96.5" cy="85.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="71.3" cy="92.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="76.1" cy="90.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="109.3" cy="89.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="87.5" cy="88.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="64.6" cy="87.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="71.6" cy="91.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="87.4" cy="92.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="117.8" cy="88.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="69.7" cy="85.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="70.3" cy="86.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="97.4" cy="88.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="56.3" cy="89.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="69.3" cy="87.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="94.8" cy="89.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="88.3" cy="86.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="77.6" cy="90.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="90.2" cy="88.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="14.0" cy="88.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="97.9" cy="87.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="54.7" cy="88.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="39.3" cy="82.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="81.6" cy="84.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="90.9" cy="84.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="65.9" cy="93.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="52.2" cy="89.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="76.2" cy="90.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="74.5" cy="87.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="106.2" cy="94.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="91.9" cy="85.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="79.8" cy="85.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="99.8" cy="91.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="71.1" cy="91.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="55.4" cy="90.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="88.3" cy="88.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="88.3" cy="86.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="70.9" cy="83.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="58.6" cy="89.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="80.6" cy="86.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="21.3" cy="88.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="90.6" cy="84.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="86.3" cy="86.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="39.9" cy="85.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="76.9" cy="91.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="54.6" cy="89.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="92.1" cy="90.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="31.3" cy="84.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="55.7" cy="86.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="91.1" cy="89.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="100.8" cy="89.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="28.6" cy="87.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="64.8" cy="90.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="55.3" cy="104.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="86.1" cy="106.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="129.3" cy="103.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="70.2" cy="105.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="63.5" cy="105.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="50.1" cy="104.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="46.5" cy="104.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="87.0" cy="105.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="94.1" cy="106.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="75.8" cy="105.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="82.9" cy="109.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="78.1" cy="104.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="78.6" cy="107.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="42.4" cy="101.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="65.6" cy="101.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="78.0" cy="109.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="58.5" cy="104.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="65.2" cy="104.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="57.8" cy="107.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="68.3" cy="103.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="94.2" cy="105.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="66.8" cy="109.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="72.3" cy="105.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="93.3" cy="104.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="89.7" cy="104.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="112.5" cy="107.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="30.1" cy="102.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="94.3" cy="102.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="65.1" cy="107.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="78.5" cy="106.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="93.9" cy="104.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="99.2" cy="105.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="98.3" cy="100.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="79.0" cy="104.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="110.7" cy="107.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="69.4" cy="106.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="72.5" cy="104.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="93.0" cy="98.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="63.6" cy="105.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="122.7" cy="104.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="97.8" cy="103.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="123.0" cy="104.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="75.0" cy="98.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="67.3" cy="105.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="79.2" cy="102.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="91.6" cy="104.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="62.8" cy="102.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="83.9" cy="107.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="75.2" cy="100.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="110.8" cy="104.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="61.2" cy="104.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="98.4" cy="106.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="61.6" cy="106.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="54.7" cy="103.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="60.1" cy="102.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="49.7" cy="102.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="78.8" cy="101.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="98.1" cy="102.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="79.2" cy="104.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="89.2" cy="102.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="111.2" cy="103.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="81.5" cy="104.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="79.9" cy="102.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="69.6" cy="101.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="40.6" cy="103.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="92.2" cy="105.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="37.3" cy="102.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="89.8" cy="99.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="75.3" cy="105.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="100.2" cy="104.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<text x="81" y="178" text-anchor="middle" font-size="9.8" fill="var(--h-space)">cut in half the wrong way</text>
<rect x="175" y="30" width="152" height="132" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="251" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">very different sizes</text>
<circle cx="244.4" cy="93.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="272.5" cy="82.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="209.2" cy="95.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="254.8" cy="87.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="271.8" cy="108.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="230.4" cy="107.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="278.0" cy="118.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="258.3" cy="71.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="235.9" cy="95.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="251.4" cy="109.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="215.5" cy="126.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="235.5" cy="102.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="285.0" cy="69.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="228.7" cy="89.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="285.3" cy="114.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="245.5" cy="69.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="267.8" cy="69.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="248.1" cy="78.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="200.9" cy="82.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="235.4" cy="75.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="251.1" cy="87.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="223.4" cy="83.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="219.4" cy="115.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="254.8" cy="68.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="233.8" cy="94.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="212.2" cy="57.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="233.1" cy="141.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="265.0" cy="84.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="237.4" cy="78.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="266.5" cy="106.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="278.8" cy="89.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="247.9" cy="83.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="223.9" cy="87.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="220.3" cy="110.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="246.7" cy="102.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="265.4" cy="78.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="252.8" cy="72.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="258.5" cy="97.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="238.0" cy="97.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="253.4" cy="95.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="237.5" cy="77.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="240.5" cy="120.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="220.5" cy="126.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="214.7" cy="96.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="237.2" cy="122.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="224.3" cy="111.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="227.4" cy="97.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="261.1" cy="89.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="245.0" cy="121.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="307.4" cy="82.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="266.3" cy="135.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="234.1" cy="87.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="263.3" cy="131.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="254.6" cy="125.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="233.0" cy="85.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="270.0" cy="107.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="231.2" cy="115.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="184.0" cy="108.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="263.6" cy="89.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="234.4" cy="100.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="277.9" cy="99.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="233.8" cy="77.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="222.8" cy="114.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="279.2" cy="108.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="225.0" cy="110.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="251.4" cy="75.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="277.2" cy="78.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="249.6" cy="72.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="245.5" cy="99.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="249.3" cy="102.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="264.5" cy="81.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="230.5" cy="107.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="259.8" cy="82.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="259.1" cy="84.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="295.4" cy="113.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="240.3" cy="100.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="228.3" cy="101.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="262.4" cy="63.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="239.0" cy="45.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="253.2" cy="101.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="249.9" cy="98.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="271.4" cy="146.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="233.6" cy="94.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="245.3" cy="99.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="194.5" cy="121.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="228.8" cy="82.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="279.0" cy="131.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="233.1" cy="103.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="232.7" cy="96.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="222.0" cy="125.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="259.2" cy="81.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="250.9" cy="77.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="222.7" cy="127.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="261.0" cy="128.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="252.6" cy="86.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="262.8" cy="99.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="233.9" cy="124.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="283.1" cy="105.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="255.7" cy="101.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="244.8" cy="102.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="236.5" cy="82.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="242.1" cy="91.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="265.0" cy="62.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="241.6" cy="70.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="269.5" cy="85.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="259.2" cy="76.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="275.0" cy="71.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="264.0" cy="84.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="245.9" cy="124.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="207.7" cy="81.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="310.9" cy="88.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="316.8" cy="86.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="310.9" cy="84.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="312.6" cy="81.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="311.9" cy="84.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="317.1" cy="85.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="311.3" cy="87.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.5" cy="82.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="311.8" cy="78.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="308.9" cy="82.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="311.2" cy="83.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="310.6" cy="82.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="311.6" cy="87.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="318.0" cy="85.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.0" cy="85.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="310.7" cy="82.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.8" cy="84.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="313.2" cy="88.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="314.9" cy="109.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="317.1" cy="112.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.6" cy="114.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="312.1" cy="109.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="311.6" cy="118.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="313.6" cy="114.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="304.9" cy="107.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="316.8" cy="110.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="308.8" cy="122.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="315.5" cy="127.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="310.9" cy="118.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.1" cy="110.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="310.0" cy="116.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="314.0" cy="115.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="307.3" cy="112.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="309.1" cy="117.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="308.7" cy="113.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="304.0" cy="111.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<text x="251" y="178" text-anchor="middle" font-size="9.8" fill="var(--h-space)">the big one gets split up</text>
<rect x="345" y="30" width="152" height="132" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="421" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">very different densities</text>
<circle cx="378.2" cy="80.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="377.9" cy="88.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="373.0" cy="80.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="378.4" cy="85.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="373.8" cy="89.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="382.3" cy="79.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="388.5" cy="90.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="372.3" cy="81.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="365.3" cy="89.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="373.8" cy="84.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="377.8" cy="92.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="381.1" cy="91.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="381.2" cy="81.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="372.1" cy="86.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="372.0" cy="86.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="382.1" cy="89.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="370.6" cy="84.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="381.3" cy="93.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="374.8" cy="92.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.7" cy="87.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.4" cy="91.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.7" cy="90.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.9" cy="87.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="371.1" cy="87.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="377.4" cy="88.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="376.0" cy="78.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="377.4" cy="81.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="382.0" cy="80.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="374.6" cy="87.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="372.4" cy="89.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="372.4" cy="94.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="374.4" cy="88.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.6" cy="97.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="371.9" cy="89.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="381.6" cy="83.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="377.3" cy="78.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="374.8" cy="82.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="369.4" cy="91.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="377.1" cy="84.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.3" cy="90.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="367.3" cy="82.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="381.8" cy="87.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="384.0" cy="82.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="377.6" cy="74.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="378.3" cy="82.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="387.8" cy="75.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="382.0" cy="86.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="371.5" cy="88.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="375.8" cy="80.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="375.2" cy="78.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="375.2" cy="89.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="364.3" cy="86.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="379.6" cy="93.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="372.8" cy="87.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="376.7" cy="82.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="375.3" cy="87.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="380.2" cy="89.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="374.5" cy="93.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="372.0" cy="85.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="378.5" cy="83.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="444.7" cy="82.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="437.2" cy="83.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="403.4" cy="88.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="470.4" cy="127.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="430.3" cy="153.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="428.3" cy="104.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="447.7" cy="123.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="383.8" cy="81.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="430.1" cy="71.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="428.5" cy="81.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="439.7" cy="95.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="461.3" cy="85.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="441.9" cy="61.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="391.1" cy="103.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="424.0" cy="66.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="436.1" cy="71.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="434.8" cy="81.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="403.2" cy="54.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="394.8" cy="102.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="443.6" cy="66.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="439.1" cy="107.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="431.0" cy="103.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="393.4" cy="110.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="470.7" cy="77.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="367.5" cy="107.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="423.5" cy="85.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="477.7" cy="112.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="428.0" cy="63.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="436.6" cy="46.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="405.5" cy="81.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="461.5" cy="50.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="403.0" cy="74.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="437.1" cy="39.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="434.5" cy="84.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="408.3" cy="121.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="451.1" cy="54.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="400.3" cy="89.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="416.4" cy="109.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="430.9" cy="101.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="422.4" cy="122.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="441.8" cy="90.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="451.9" cy="110.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="425.0" cy="54.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="419.6" cy="72.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="420.1" cy="123.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="423.4" cy="120.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="449.4" cy="99.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="426.7" cy="129.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="440.5" cy="89.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="429.5" cy="87.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="412.9" cy="103.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="450.6" cy="98.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="408.6" cy="75.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="431.7" cy="55.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="464.3" cy="53.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="407.4" cy="86.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="430.3" cy="68.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="396.5" cy="103.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="420.3" cy="77.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="398.5" cy="108.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="423.5" cy="70.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="419.6" cy="114.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="434.4" cy="108.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="466.5" cy="87.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="437.8" cy="74.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="446.0" cy="118.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="430.4" cy="98.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="426.1" cy="83.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="413.1" cy="81.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="391.8" cy="105.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="433.0" cy="84.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="467.5" cy="92.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="442.0" cy="55.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="419.7" cy="74.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="467.9" cy="116.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="422.0" cy="135.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="417.9" cy="84.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="404.7" cy="60.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="410.3" cy="83.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="426.1" cy="67.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="475.6" cy="97.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="427.0" cy="117.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="408.7" cy="70.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="418.2" cy="84.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="426.6" cy="71.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="393.7" cy="117.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="434.3" cy="82.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="447.0" cy="100.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="438.6" cy="69.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="444.8" cy="99.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="403.1" cy="100.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="394.0" cy="99.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="459.9" cy="59.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="455.7" cy="86.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="397.5" cy="103.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="436.1" cy="109.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="432.1" cy="109.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="443.5" cy="54.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="436.1" cy="126.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="420.4" cy="105.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<text x="421" y="178" text-anchor="middle" font-size="9.8" fill="var(--h-space)">the loose one loses its edge</text>
<rect x="515" y="30" width="152" height="132" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="591" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--md-default-fg-color)">shapes that are not blobs</text>
<circle cx="636.3" cy="121.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="654.6" cy="104.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="589.5" cy="72.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="561.3" cy="62.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="574.6" cy="99.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="607.8" cy="86.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="654.7" cy="91.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="527.4" cy="99.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="543.3" cy="73.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="571.8" cy="91.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="601.0" cy="132.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="597.5" cy="125.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="557.1" cy="68.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="603.7" cy="126.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="651.9" cy="100.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="609.5" cy="100.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="571.7" cy="106.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="605.1" cy="130.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="644.6" cy="114.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="583.3" cy="65.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="592.7" cy="65.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="608.2" cy="88.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="535.9" cy="76.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="642.3" cy="120.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="586.1" cy="118.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="601.4" cy="78.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="611.1" cy="101.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="566.0" cy="89.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="602.5" cy="83.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="596.9" cy="77.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="533.4" cy="87.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="570.6" cy="95.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="616.5" cy="96.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="598.6" cy="72.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="638.4" cy="123.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="580.2" cy="117.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="609.1" cy="87.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="589.3" cy="71.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="622.1" cy="127.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="647.7" cy="110.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="658.0" cy="92.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="579.8" cy="65.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="531.0" cy="95.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="598.9" cy="126.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="560.9" cy="63.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="528.6" cy="93.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="525.7" cy="106.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="573.9" cy="60.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="640.2" cy="120.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="524.0" cy="95.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="525.9" cy="104.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="609.2" cy="84.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="600.3" cy="79.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="652.2" cy="83.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="593.3" cy="127.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="637.1" cy="122.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="612.5" cy="105.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="573.8" cy="110.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="578.2" cy="61.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="582.9" cy="110.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="634.7" cy="117.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="569.5" cy="88.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="618.3" cy="124.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="568.5" cy="66.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="561.5" cy="65.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="536.0" cy="75.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="528.6" cy="102.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="646.4" cy="108.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="572.9" cy="95.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="539.8" cy="77.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="608.9" cy="96.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="609.5" cy="87.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="645.6" cy="113.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="604.3" cy="85.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="603.8" cy="84.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="569.5" cy="64.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="541.9" cy="74.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="594.3" cy="71.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="612.7" cy="127.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="645.7" cy="110.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="587.4" cy="118.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="536.3" cy="85.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="624.2" cy="124.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="631.6" cy="124.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="577.5" cy="109.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="574.4" cy="63.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="578.0" cy="110.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="627.7" cy="120.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="648.7" cy="104.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="546.1" cy="77.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="529.0" cy="76.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="600.4" cy="125.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="616.2" cy="93.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="531.2" cy="97.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="603.1" cy="80.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="574.7" cy="61.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="589.3" cy="69.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="607.1" cy="123.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="618.3" cy="128.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="612.1" cy="125.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="614.7" cy="102.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="639.0" cy="116.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="575.8" cy="105.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="549.9" cy="69.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="589.1" cy="122.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="537.3" cy="88.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="578.8" cy="60.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="611.7" cy="92.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="554.9" cy="65.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="580.6" cy="117.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="544.2" cy="75.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="572.9" cy="94.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="574.6" cy="63.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="525.4" cy="97.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="650.5" cy="100.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="570.4" cy="81.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="585.9" cy="122.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="653.3" cy="91.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="551.8" cy="67.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="655.0" cy="99.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="525.9" cy="104.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="621.0" cy="127.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="529.7" cy="87.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="583.3" cy="117.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="651.8" cy="97.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="655.2" cy="100.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="530.2" cy="82.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="620.0" cy="130.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="642.6" cy="112.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="595.8" cy="77.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="528.6" cy="89.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="596.9" cy="74.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="631.5" cy="123.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="529.5" cy="88.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="654.7" cy="90.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="573.3" cy="101.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="570.3" cy="104.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="593.3" cy="129.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="592.1" cy="122.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="611.6" cy="108.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="646.6" cy="110.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="584.3" cy="72.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="655.2" cy="89.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="537.4" cy="80.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="558.2" cy="63.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="627.3" cy="127.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="588.7" cy="67.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="599.3" cy="124.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="546.3" cy="71.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="643.9" cy="114.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="602.0" cy="81.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="610.5" cy="109.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="621.0" cy="126.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="554.7" cy="65.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="609.2" cy="127.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="576.0" cy="64.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="566.0" cy="62.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="657.2" cy="92.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="545.5" cy="70.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="550.9" cy="73.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="569.7" cy="100.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="589.6" cy="121.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="577.9" cy="112.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="545.2" cy="71.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="627.7" cy="125.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="557.5" cy="65.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="570.5" cy="88.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="577.1" cy="113.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="615.7" cy="126.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="605.8" cy="124.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<text x="591" y="178" text-anchor="middle" font-size="9.8" fill="var(--h-space)">no straight line can do it</text>
</svg>

Those are real k-means results, not illustrations. Each failure traces back to
the algorithm: a point joins the cluster whose centre is nearest, and a centre
is a single point with no shape and no spread. A long thin cluster has no useful
centre. A large sparse cluster loses its outer edges to a tight neighbour whose
centre is closer to them.

Two of these three assumptions can be relaxed without leaving the family.

## Gaussian mixtures and the EM algorithm

A Gaussian mixture model assumes your data came from k normal distributions
mixed together. Each one has a mean, a covariance, and a weight saying what
fraction of the rows came from it. The density of the whole mixture is

$$
p(x) = \sum_{j=1}^{k} \pi_j \, \mathcal{N}(x \mid \mu_j, \Sigma_j)
$$

with the weights $\pi_j$ summing to one. Fitting the model means finding the
means, the covariances and the weights that make your data most likely.

Two things change compared with k-means, and both of them matter.

**Each cluster gets a shape.** A covariance matrix describes a spread with a
direction, so a component can be a long tilted ellipse rather than a ball. Two
of the four failures above stop being failures.

**Every row gets a probability for every cluster** rather than a single label.
A row in the overlap between two components comes back as 55 per cent one and
45 per cent the other, which is a true description of your uncertainty instead
of a coin flip hidden inside a label.

<svg viewBox="0 0 680 300" role="img" aria-labelledby="c4-title c4-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="c4-title">k-means and a Gaussian mixture on the same tilted data</title>
<desc id="c4-desc">Two long tilted bands lying side by side. On the left k-means places its two centroids at opposite ends of the pair of bands and draws one straight boundary across them, so each cluster takes half of each band and almost none of the real structure is recovered. On the right a Gaussian mixture fits one long tilted ellipse to each band and recovers them almost exactly, because a covariance matrix can describe a spread that has a direction while a single centre cannot.</desc>
<clipPath id="c4clipA"><rect x="5" y="38" width="306" height="206" rx="10"/></clipPath>
<rect x="5" y="38" width="306" height="206" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="158" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--md-default-fg-color)">k-means</text>
<text x="158" y="35" text-anchor="middle" font-size="10.4" font-weight="600" fill="var(--h-space)">55% of the bands recovered</text>
<g clip-path="url(#c4clipA)"><line x1="-50.6" y1="-266.7" x2="344.3" y2="532.2" stroke="var(--h-steel)" stroke-width="2" stroke-dasharray="6 4"/></g>
<circle cx="130.3" cy="95.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="201.9" cy="70.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="187.5" cy="61.9" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="108.0" cy="117.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="119.4" cy="113.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="112.7" cy="126.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="155.9" cy="80.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="126.9" cy="99.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="168.0" cy="80.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="46.4" cy="159.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="215.8" cy="71.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="131.1" cy="110.5" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="154.8" cy="66.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="127.0" cy="108.1" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="125.1" cy="130.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="143.6" cy="71.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="166.8" cy="70.9" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="106.2" cy="81.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="124.3" cy="105.5" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="167.9" cy="87.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="102.0" cy="145.2" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="50.3" cy="130.2" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="130.9" cy="58.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="106.6" cy="131.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="46.2" cy="166.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="88.9" cy="118.4" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="116.2" cy="125.7" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="77.7" cy="140.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="64.1" cy="150.1" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="132.2" cy="98.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="165.9" cy="61.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="120.8" cy="108.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="89.8" cy="112.4" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="153.4" cy="95.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="163.3" cy="76.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="134.2" cy="136.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="168.8" cy="103.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="175.1" cy="61.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="126.7" cy="115.1" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="89.1" cy="118.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="144.2" cy="84.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="133.5" cy="78.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="177.6" cy="59.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="63.5" cy="127.1" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="101.6" cy="122.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="97.7" cy="135.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="55.7" cy="161.9" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="141.7" cy="104.0" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="165.6" cy="100.0" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="101.3" cy="130.2" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="198.1" cy="61.9" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="168.9" cy="74.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="164.2" cy="87.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="165.7" cy="113.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="177.7" cy="74.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="67.3" cy="138.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="152.6" cy="70.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="156.0" cy="76.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="53.4" cy="161.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="153.9" cy="100.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="104.7" cy="84.4" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="163.1" cy="69.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="97.2" cy="92.2" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="114.8" cy="76.1" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="154.4" cy="101.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="87.6" cy="122.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="156.7" cy="78.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="122.7" cy="97.9" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="151.1" cy="80.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="105.8" cy="114.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="181.9" cy="67.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="172.1" cy="102.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="124.8" cy="109.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="167.5" cy="92.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="190.5" cy="63.0" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="220.2" cy="54.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="52.9" cy="140.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="167.4" cy="65.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="151.6" cy="84.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="125.1" cy="100.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="83.7" cy="130.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="194.8" cy="70.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="73.6" cy="141.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="162.5" cy="91.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="190.5" cy="58.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="56.3" cy="148.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="113.2" cy="103.5" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="80.3" cy="156.7" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="136.7" cy="83.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="209.3" cy="66.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="233.2" cy="51.0" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="49.5" cy="156.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="109.1" cy="125.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="163.0" cy="77.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="211.0" cy="62.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="124.7" cy="202.4" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="118.1" cy="168.4" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="229.1" cy="119.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="174.0" cy="164.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="112.0" cy="192.4" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="173.8" cy="167.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="94.1" cy="204.7" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="259.4" cy="117.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="95.6" cy="203.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="204.5" cy="167.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="185.2" cy="129.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="105.2" cy="211.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="196.1" cy="172.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="218.6" cy="135.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="194.7" cy="152.9" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="180.9" cy="152.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="223.4" cy="148.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="174.3" cy="152.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="157.8" cy="107.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="173.6" cy="181.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="197.0" cy="139.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="127.7" cy="193.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="205.7" cy="136.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="159.8" cy="199.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="127.1" cy="208.5" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="183.5" cy="145.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="250.0" cy="112.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="202.6" cy="113.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="150.8" cy="186.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="201.4" cy="139.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="125.9" cy="139.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="169.8" cy="175.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="180.9" cy="170.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="60.6" cy="231.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="179.1" cy="157.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="114.6" cy="182.2" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="135.8" cy="181.2" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="105.9" cy="215.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="96.5" cy="204.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="104.9" cy="157.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="199.0" cy="122.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="269.8" cy="147.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="169.6" cy="164.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="228.0" cy="140.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="152.5" cy="162.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="80.8" cy="220.7" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="162.0" cy="134.0" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="183.6" cy="137.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="142.7" cy="163.9" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="182.6" cy="151.0" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="197.1" cy="145.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="126.3" cy="183.5" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="90.0" cy="189.9" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="155.2" cy="162.1" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="162.5" cy="172.7" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="143.3" cy="156.9" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="214.9" cy="130.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="251.8" cy="112.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="156.1" cy="184.2" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="207.1" cy="148.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="219.1" cy="142.2" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="224.9" cy="175.4" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="211.4" cy="118.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="147.0" cy="166.7" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="206.3" cy="143.0" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="257.3" cy="89.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="204.3" cy="133.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="137.6" cy="175.9" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="217.4" cy="174.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="231.2" cy="127.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="183.1" cy="144.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="130.8" cy="159.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="228.5" cy="94.0" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="99.8" cy="181.5" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="202.4" cy="161.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="185.8" cy="189.6" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="109.0" cy="190.4" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="227.1" cy="125.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="178.8" cy="140.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="115.6" cy="198.2" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="196.5" cy="141.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="160.9" cy="193.3" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="76.4" cy="212.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="140.6" cy="188.0" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="179.5" cy="150.1" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="196.2" cy="137.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="178.5" cy="158.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="169.4" cy="156.9" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="192.0" cy="148.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="153.9" cy="159.1" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="221.5" cy="121.3" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="181.0" cy="164.5" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="188.1" cy="160.7" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="181.9" cy="124.8" r="2.6" fill="var(--h-cyan)" opacity="0.88"/>
<circle cx="120.6" cy="194.6" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="107.7" cy="152.1" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cherry)" stroke-width="2.4"/>
<line x1="104.2" y1="152.1" x2="111.2" y2="152.1" stroke="var(--h-cherry)" stroke-width="1.8"/>
<line x1="107.7" y1="148.6" x2="107.7" y2="155.6" stroke="var(--h-cherry)" stroke-width="1.8"/>
<circle cx="186.0" cy="113.4" r="6.5" fill="var(--md-default-bg-color)" stroke="var(--h-cyan)" stroke-width="2.4"/>
<line x1="182.5" y1="113.4" x2="189.5" y2="113.4" stroke="var(--h-cyan)" stroke-width="1.8"/>
<line x1="186.0" y1="109.9" x2="186.0" y2="116.9" stroke="var(--h-cyan)" stroke-width="1.8"/>
<rect x="369" y="38" width="306" height="206" rx="10" fill="var(--h-surface)" stroke="var(--h-cherry-line)"/>
<text x="522" y="20" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--h-cherry)">Gaussian mixture</text>
<text x="522" y="35" text-anchor="middle" font-size="10.4" font-weight="600" fill="var(--h-cherry)">98% of the bands recovered</text>
<ellipse cx="535.5" cy="160.9" rx="52.4" ry="14.4" transform="rotate(149.3 535.5 160.9)" fill="none" stroke="var(--h-cherry)" stroke-width="1.6" opacity="0.55"/>
<ellipse cx="535.5" cy="160.9" rx="104.9" ry="28.9" transform="rotate(149.3 535.5 160.9)" fill="none" stroke="var(--h-cherry)" stroke-width="1.6" opacity="0.3"/>
<ellipse cx="497.1" cy="101.2" rx="51.8" ry="13.3" transform="rotate(147.3 497.1 101.2)" fill="none" stroke="var(--h-cyan)" stroke-width="1.6" opacity="0.55"/>
<ellipse cx="497.1" cy="101.2" rx="103.5" ry="26.6" transform="rotate(147.3 497.1 101.2)" fill="none" stroke="var(--h-cyan)" stroke-width="1.6" opacity="0.3"/>
<circle cx="494.3" cy="95.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="565.9" cy="70.7" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="551.5" cy="61.9" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="472.0" cy="117.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="483.4" cy="113.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="476.7" cy="126.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="519.9" cy="80.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="490.9" cy="99.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="532.0" cy="80.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="410.4" cy="159.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="579.8" cy="71.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="495.1" cy="110.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="518.8" cy="66.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="491.0" cy="108.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="489.1" cy="130.6" r="2.6" fill="var(--h-cyan)" opacity="0.89"/>
<circle cx="507.6" cy="71.7" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="530.8" cy="70.9" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="470.2" cy="81.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="488.3" cy="105.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="531.9" cy="87.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="466.0" cy="145.2" r="2.6" fill="var(--h-cyan)" opacity="0.89"/>
<circle cx="414.3" cy="130.2" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="494.9" cy="58.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="470.6" cy="131.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="410.2" cy="166.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="452.9" cy="118.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="480.2" cy="125.7" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="441.7" cy="140.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="428.1" cy="150.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="496.2" cy="98.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="529.9" cy="61.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="484.8" cy="108.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="453.8" cy="112.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="517.4" cy="95.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="527.3" cy="76.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="498.2" cy="136.8" r="2.6" fill="var(--h-cyan)" opacity="0.60"/>
<circle cx="532.8" cy="103.4" r="2.6" fill="var(--h-cyan)" opacity="0.89"/>
<circle cx="539.1" cy="61.2" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="490.7" cy="115.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="453.1" cy="118.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="508.2" cy="84.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="497.5" cy="78.2" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="541.6" cy="59.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="427.5" cy="127.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="465.6" cy="122.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="461.7" cy="135.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="419.7" cy="161.9" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="505.7" cy="104.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="529.6" cy="100.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="465.3" cy="130.2" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="562.1" cy="61.9" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="532.9" cy="74.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="528.2" cy="87.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="529.7" cy="113.5" r="2.6" fill="var(--h-cyan)" opacity="0.80"/>
<circle cx="541.7" cy="74.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="431.3" cy="138.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="516.6" cy="70.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="520.0" cy="76.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="417.4" cy="161.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="517.9" cy="100.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="468.7" cy="84.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="527.1" cy="69.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="461.2" cy="92.2" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="478.8" cy="76.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="518.4" cy="101.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="451.6" cy="122.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="520.7" cy="78.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="486.7" cy="97.9" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="515.1" cy="80.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="469.8" cy="114.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="545.9" cy="67.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="536.1" cy="102.3" r="2.6" fill="var(--h-cyan)" opacity="0.89"/>
<circle cx="488.8" cy="109.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="531.5" cy="92.2" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="554.5" cy="63.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="584.2" cy="54.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="416.9" cy="140.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="531.4" cy="65.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="515.6" cy="84.2" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="489.1" cy="100.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="447.7" cy="130.3" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="558.8" cy="70.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="437.6" cy="141.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="526.5" cy="91.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="554.5" cy="58.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="420.3" cy="148.8" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="477.2" cy="103.5" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="444.3" cy="156.7" r="2.6" fill="var(--h-cyan)" opacity="0.89"/>
<circle cx="500.7" cy="83.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="573.3" cy="66.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="597.2" cy="51.0" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="413.5" cy="156.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="473.1" cy="125.6" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="527.0" cy="77.4" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="575.0" cy="62.1" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="488.7" cy="202.4" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="482.1" cy="168.4" r="2.6" fill="var(--h-cherry)" opacity="0.89"/>
<circle cx="593.1" cy="119.3" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="538.0" cy="164.3" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="476.0" cy="192.4" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="537.8" cy="167.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="458.1" cy="204.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="623.4" cy="117.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="459.6" cy="203.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="568.5" cy="167.4" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="549.2" cy="129.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="469.2" cy="211.3" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="560.1" cy="172.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="582.6" cy="135.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="558.7" cy="152.9" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="544.9" cy="152.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="587.4" cy="148.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="538.3" cy="152.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="521.8" cy="107.7" r="2.6" fill="var(--h-cyan)" opacity="0.90"/>
<circle cx="537.6" cy="181.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="561.0" cy="139.4" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="491.7" cy="193.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="569.7" cy="136.4" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="523.8" cy="199.3" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="491.1" cy="208.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="547.5" cy="145.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="614.0" cy="112.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="566.6" cy="113.7" r="2.6" fill="var(--h-cherry)" opacity="0.89"/>
<circle cx="514.8" cy="186.0" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="565.4" cy="139.4" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="489.9" cy="139.8" r="2.6" fill="var(--h-cyan)" opacity="0.73"/>
<circle cx="533.8" cy="175.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="544.9" cy="170.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="424.6" cy="231.0" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="543.1" cy="157.1" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="478.6" cy="182.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="499.8" cy="181.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="469.9" cy="215.0" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="460.5" cy="204.3" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="468.9" cy="157.6" r="2.6" fill="var(--h-cyan)" opacity="0.36"/>
<circle cx="563.0" cy="122.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="633.8" cy="147.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="533.6" cy="164.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="592.0" cy="140.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="516.5" cy="162.3" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="444.8" cy="220.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="526.0" cy="134.0" r="2.6" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="547.6" cy="137.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="506.7" cy="163.9" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="546.6" cy="151.0" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="561.1" cy="145.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="490.3" cy="183.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="454.0" cy="189.9" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="519.2" cy="162.1" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="526.5" cy="172.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="507.3" cy="156.9" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="578.9" cy="130.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="615.8" cy="112.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="520.1" cy="184.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="571.1" cy="148.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="583.1" cy="142.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="588.9" cy="175.4" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="575.4" cy="118.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="511.0" cy="166.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="570.3" cy="143.0" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="621.3" cy="89.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="568.3" cy="133.1" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="501.6" cy="175.9" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="581.4" cy="174.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="595.2" cy="127.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="547.1" cy="144.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="494.8" cy="159.0" r="2.6" fill="var(--h-cherry)" opacity="0.89"/>
<circle cx="592.5" cy="94.0" r="2.6" fill="var(--h-cherry)" opacity="0.87"/>
<circle cx="463.8" cy="181.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="566.4" cy="161.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="549.8" cy="189.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="473.0" cy="190.4" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="591.1" cy="125.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="542.8" cy="140.1" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="479.6" cy="198.2" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="560.5" cy="141.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="524.9" cy="193.3" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="440.4" cy="212.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="504.6" cy="188.0" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="543.5" cy="150.1" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="560.2" cy="137.8" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="542.5" cy="158.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="533.4" cy="156.9" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="556.0" cy="148.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="517.9" cy="159.1" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="585.5" cy="121.3" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="545.0" cy="164.5" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="552.1" cy="160.7" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<circle cx="545.9" cy="124.8" r="2.6" fill="var(--h-cherry)" opacity="0.88"/>
<circle cx="484.6" cy="194.6" r="2.6" fill="var(--h-cherry)" opacity="0.90"/>
<text x="340" y="276" text-anchor="middle" font-size="12" fill="var(--h-graphite)">A centre has no direction. A covariance matrix does, and that is the whole difference here.</text>
</svg>

Both panels are the same 190 points, and I know which band each point came from
because I built them that way. **k-means puts 55 per cent of them in the right
band, which is barely better than a coin toss. The mixture gets 98 per cent.**

Look at where k-means placed its two centres: at opposite ends of the pair of
bands, not one in each band. That is where the squared distance is lowest, so
that is where the algorithm goes. A centre is a single point with no direction,
and there is no way for a point to represent a long diagonal band.

```python
from sklearn.mixture import GaussianMixture

gm = GaussianMixture(n_components=3, covariance_type="full", n_init=10, random_state=0)
gm.fit(X_scaled)

labels = gm.predict(X_scaled)
proba = gm.predict_proba(X_scaled)
```

`proba` has one row per data row and one column per component, and each row sums
to 1. Most rows come back looking like `[0.00 0.99 0.01]`, which means the model
is sure. The interesting ones look like `[0.39 0.61 0.00]`. That row is a coin
toss between two groups, and `labels` will quietly record it as group 1 with no
hint that it was close. Sort by `proba.max(axis=1)` and read the bottom of the
list before you trust any clustering you are going to act on.

### How EM fits it

You cannot fit this model directly. To work out the mean of a component you
need to know which rows belong to it, and to work out which rows belong to it
you need its mean. Expectation maximisation breaks that circle by guessing one
and improving the other, over and over.

**E step.** Given the current means, covariances and weights, compute for every
row the probability that it came from each component. These are called the
responsibilities.

**M step.** Given those probabilities, update each component's mean, covariance
and weight using every row, weighted by how much responsibility that component
has for it.

Repeat until the likelihood stops improving. Each round is guaranteed not to
make the likelihood worse, which is the same kind of guarantee k-means has, with
the same consequence: it converges, and not necessarily to the best answer.

If that pair of steps feels familiar, compare it with the k-means loop in the
diagram above. Assign points to clusters, then move the clusters. EM is the same
loop with the hard assignment replaced by a probability, and with a shape
attached to each cluster. **k-means is the limiting case of a Gaussian mixture**
where every component is a sphere of the same size and every responsibility is
rounded to zero or one.

!!! ml "ML connection"
    The Probability page defined likelihood as how probable your data is under a
    model, and said that maximising it is where most training objectives come
    from. On the Classification page that same idea became cross-entropy loss.
    Here it stays in its original form: EM maximises the likelihood of your rows
    under the mixture, and because that likelihood is a real number you can
    compute, you can compare models with it. Nothing else on this page gives you
    that, and the next section is where it pays off.

### covariance_type

One argument controls how much shape each component is allowed, and it trades
flexibility against the number of parameters you have to estimate.

| Value | Each component can be | Parameters per component in $d$ dimensions |
|---|---|---|
| `"full"` | Any ellipse, any tilt | $d(d+1)/2$ |
| `"tied"` | Any ellipse, same one for all | shared |
| `"diag"` | An ellipse aligned to the axes | $d$ |
| `"spherical"` | A ball | 1 |

Start with `"full"`. Move to `"diag"` when you have many columns and not many
rows, because a full covariance in fifty dimensions means estimating 1275
numbers per component and you probably cannot afford that.
## Choosing k

Both methods so far need you to say how many groups to look for. This is the
question students most want a formula for, and there isn't one. There are three
tools, they disagree, and knowing how they disagree is more useful than knowing
how to run them.

Below are all three computed on one dataset that I built with four groups in it,
so the right answer is known.

<svg viewBox="0 0 680 262" role="img" aria-labelledby="c5-title c5-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="c5-title">Three ways of choosing k, on data with four real groups</title>
<desc id="c5-desc">Three curves computed on the same dataset, which was built with four groups. Inertia falls smoothly as k grows with no obvious bend. The silhouette score peaks clearly at k equals four. The Bayesian information criterion of a Gaussian mixture reaches its lowest value at k equals three, and only narrowly below its value at four. The methods do not agree.</desc>
<rect x="5" y="40" width="204" height="152" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="107" y="21" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">Elbow (inertia)</text>
<text x="107" y="35" text-anchor="middle" font-size="9.8" fill="var(--h-space)">lower is better</text>
<line x1="29" y1="166" x2="203" y2="166" stroke="var(--h-surface-line)" stroke-width="1"/>
<line x1="29" y1="50" x2="29" y2="166" stroke="var(--h-surface-line)" stroke-width="1"/>
<polyline points="35.0,54.0 58.1,107.4 81.3,146.7 104.4,153.3 127.6,156.7 150.7,160.0 173.9,163.4 197.0,166.0" fill="none" stroke="var(--h-graphite)" stroke-width="2.1"/>
<circle cx="35.0" cy="54.0" r="3" fill="var(--h-graphite)"/>
<circle cx="58.1" cy="107.4" r="3" fill="var(--h-graphite)"/>
<circle cx="81.3" cy="146.7" r="3" fill="var(--h-graphite)"/>
<circle cx="104.4" cy="153.3" r="3" fill="var(--h-graphite)"/>
<circle cx="127.6" cy="156.7" r="3" fill="var(--h-graphite)"/>
<circle cx="150.7" cy="160.0" r="3" fill="var(--h-graphite)"/>
<circle cx="173.9" cy="163.4" r="3" fill="var(--h-graphite)"/>
<circle cx="197.0" cy="166.0" r="3" fill="var(--h-graphite)"/>
<text x="35.0" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">2</text>
<text x="81.3" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">4</text>
<text x="127.6" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">6</text>
<text x="173.9" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">8</text>
<text x="24" y="60" text-anchor="end" font-size="9" fill="var(--h-space)">high</text>
<text x="24" y="166" text-anchor="end" font-size="9" fill="var(--h-space)">low</text>
<text x="107" y="212" text-anchor="middle" font-size="10.2" fill="var(--h-space)">a bend, but at 3 or at 4?</text>
<rect x="230" y="40" width="204" height="152" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="332" y="21" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">Silhouette</text>
<text x="332" y="35" text-anchor="middle" font-size="9.8" fill="var(--h-space)">higher is better</text>
<line x1="254" y1="166" x2="428" y2="166" stroke="var(--h-surface-line)" stroke-width="1"/>
<line x1="254" y1="50" x2="254" y2="166" stroke="var(--h-surface-line)" stroke-width="1"/>
<polyline points="260.0,114.7 283.1,94.0 306.3,54.0 329.4,88.7 352.6,117.0 375.7,147.6 398.9,166.0 422.0,161.9" fill="none" stroke="var(--h-graphite)" stroke-width="2.1"/>
<circle cx="260.0" cy="114.7" r="3" fill="var(--h-graphite)"/>
<circle cx="283.1" cy="94.0" r="3" fill="var(--h-graphite)"/>
<circle cx="306.3" cy="54.0" r="4.6" fill="var(--h-cherry)"/>
<circle cx="329.4" cy="88.7" r="3" fill="var(--h-graphite)"/>
<circle cx="352.6" cy="117.0" r="3" fill="var(--h-graphite)"/>
<circle cx="375.7" cy="147.6" r="3" fill="var(--h-graphite)"/>
<circle cx="398.9" cy="166.0" r="3" fill="var(--h-graphite)"/>
<circle cx="422.0" cy="161.9" r="3" fill="var(--h-graphite)"/>
<line x1="306.3" y1="54.0" x2="306.3" y2="166" stroke="var(--h-cherry)" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.8"/>
<text x="260.0" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">2</text>
<text x="306.3" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">4</text>
<text x="352.6" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">6</text>
<text x="398.9" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">8</text>
<text x="249" y="60" text-anchor="end" font-size="9" fill="var(--h-space)">high</text>
<text x="249" y="166" text-anchor="end" font-size="9" fill="var(--h-space)">low</text>
<text x="332" y="212" text-anchor="middle" font-size="10.2" fill="var(--h-cherry)">a clear peak at k = 4</text>
<rect x="455" y="40" width="204" height="152" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="557" y="21" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">BIC (mixture model)</text>
<text x="557" y="35" text-anchor="middle" font-size="9.8" fill="var(--h-space)">lower is better</text>
<line x1="479" y1="166" x2="653" y2="166" stroke="var(--h-surface-line)" stroke-width="1"/>
<line x1="479" y1="50" x2="479" y2="166" stroke="var(--h-surface-line)" stroke-width="1"/>
<polyline points="485.0,132.8 508.1,166.0 531.3,155.3 554.4,130.8 577.6,109.5 600.7,88.6 623.9,76.0 647.0,54.0" fill="none" stroke="var(--h-graphite)" stroke-width="2.1"/>
<circle cx="485.0" cy="132.8" r="3" fill="var(--h-graphite)"/>
<circle cx="508.1" cy="166.0" r="4.6" fill="var(--h-cherry)"/>
<circle cx="531.3" cy="155.3" r="3" fill="var(--h-graphite)"/>
<circle cx="554.4" cy="130.8" r="3" fill="var(--h-graphite)"/>
<circle cx="577.6" cy="109.5" r="3" fill="var(--h-graphite)"/>
<circle cx="600.7" cy="88.6" r="3" fill="var(--h-graphite)"/>
<circle cx="623.9" cy="76.0" r="3" fill="var(--h-graphite)"/>
<circle cx="647.0" cy="54.0" r="3" fill="var(--h-graphite)"/>
<line x1="508.1" y1="166.0" x2="508.1" y2="166" stroke="var(--h-cherry)" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.8"/>
<text x="485.0" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">2</text>
<text x="531.3" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">4</text>
<text x="577.6" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">6</text>
<text x="623.9" y="181" text-anchor="middle" font-size="9.5" fill="var(--h-space)">8</text>
<text x="474" y="60" text-anchor="end" font-size="9" fill="var(--h-space)">high</text>
<text x="474" y="166" text-anchor="end" font-size="9" fill="var(--h-space)">low</text>
<text x="557" y="212" text-anchor="middle" font-size="10.2" fill="var(--h-cherry)">dips at k = 3, only just</text>
<text x="340" y="252" text-anchor="middle" font-size="12" fill="var(--h-graphite)">k runs along the bottom. The data really has four groups, and only one method points cleanly at it.</text>
</svg>

**The elbow method** plots inertia against k and looks for the bend. Inertia
always falls as k grows, because more centroids means every point is closer to
one, and at k equal to the number of rows it reaches zero. So you are not
looking for the lowest value, you are looking for where the fall slows down.
On textbook data there is a sharp corner. On real data the curve rounds off and
two people reading the same chart pick different k. Look at the left panel and
decide whether the bend is at 3 or at 4 before you read on.

**The silhouette score** asks, for every point, how much closer it is to its own
cluster than to the nearest other cluster. It runs from -1 to 1, higher is
better, and unlike inertia it can be compared across different k. It peaked at
4, which is correct.

**BIC** is only available for the mixture model. It takes the likelihood EM
maximised and penalises the model for every parameter it used, so adding
components stops helping once they stop paying for themselves. Lower is better.
It bottomed out at 3, which is wrong. The margin was 1850 against 1863 at
k = 4, a gap small enough that it is not strong evidence for either.

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

for k in range(2, 10):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_scaled)
    gm = GaussianMixture(n_components=k, n_init=5, random_state=0).fit(X_scaled)
    print(k, round(km.inertia_), round(silhouette_score(X_scaled, km.labels_), 3), round(gm.bic(X_scaled)))
```

So the honest summary is this. BIC is the only one of the three with a
principled basis, because it is comparing how probable your data is under
competing models rather than measuring geometry. It is still not an oracle. The
four groups in that dataset overlapped enough that a three-component model with
one elongated ellipse explained the rows almost as cheaply as the true four. I
tightened the same four groups slightly and BIC moved to 4.

!!! tip "What to actually do"
    Compute all three. Where they agree, you have a defensible k. Where they
    disagree, take the two or three candidates they suggest, look at the
    clusters each one produces, and pick the grouping you can explain to
    somebody. That is not a cop-out. How many groups exist in a population is
    frequently not a question with one answer, and a method that always returns
    a confident number would be lying to you.

## When you would rather not pick k: hierarchical clustering

Hierarchical clustering starts with every row as its own cluster and repeatedly
merges the two closest, recording every merge, until everything is in one
cluster. You get a tree, not a grouping. The grouping comes from deciding where
to cut the tree, after you have seen it.

<svg viewBox="0 0 680 320" role="img" aria-labelledby="c6-title c6-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="c6-title">A dendrogram, and the cut that turns it into clusters</title>
<desc id="c6-desc">A tree built by repeatedly merging the two closest groups, starting from fourteen individual points at the bottom. The height of each horizontal join is how far apart the two things being merged were. A horizontal dashed line drawn across the tree cuts it into three clusters. Sliding that line up gives fewer and larger clusters, sliding it down gives more and smaller ones, and you choose where it goes after you see the tree.</desc>
<line x1="36" y1="274.0" x2="36" y2="38.3" stroke="var(--h-surface-line)" stroke-width="1"/>
<text x="30" y="42.3" text-anchor="end" font-size="9.5" fill="var(--h-space)">far</text>
<text x="30" y="274.0" text-anchor="end" font-size="9.5" fill="var(--h-space)">near</text>
<text x="14" y="167" font-size="10.5" fill="var(--h-space)" transform="rotate(-90 14 167)" text-anchor="middle">distance at merge</text>
<polyline points="142.5,274.0 142.5,257.7 187.7,257.7 187.7,274.0" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="97.2,274.0 97.2,253.1 165.1,253.1 165.1,257.7" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="52.0,274.0 52.0,246.2 131.2,246.2 131.2,253.1" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="232.9,274.0 232.9,265.6 278.2,265.6 278.2,274.0" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="368.6,274.0 368.6,254.0 413.8,254.0 413.8,274.0" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="323.4,274.0 323.4,251.1 391.2,251.1 391.2,254.0" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="255.5,265.6 255.5,226.9 357.3,226.9 357.3,251.1" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="594.8,274.0 594.8,268.9 640.0,268.9 640.0,274.0" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="549.5,274.0 549.5,265.1 617.4,265.1 617.4,268.9" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="504.3,274.0 504.3,253.8 583.5,253.8 583.5,265.1" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="459.1,274.0 459.1,222.3 543.9,222.3 543.9,253.8" fill="none" stroke="var(--h-graphite)" stroke-width="2.2" opacity="1.0" stroke-linejoin="round"/>
<polyline points="306.4,226.9 306.4,76.8 501.5,76.8 501.5,222.3" fill="none" stroke="var(--h-steel)" stroke-width="1.6" opacity="0.55" stroke-linejoin="round"/>
<polyline points="91.6,246.2 91.6,59.7 404.0,59.7 404.0,76.8" fill="none" stroke="var(--h-steel)" stroke-width="1.6" opacity="0.55" stroke-linejoin="round"/>
<text x="52.0" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">N</text>
<text x="97.2" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">L</text>
<text x="142.5" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">K</text>
<text x="187.7" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">M</text>
<text x="232.9" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">A</text>
<text x="278.2" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">D</text>
<text x="323.4" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">E</text>
<text x="368.6" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">B</text>
<text x="413.8" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">C</text>
<text x="459.1" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">G</text>
<text x="504.3" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">J</text>
<text x="549.5" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">H</text>
<text x="594.8" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">F</text>
<text x="640.0" y="290.0" text-anchor="middle" font-size="10" fill="var(--h-space)">I</text>
<line x1="36" y1="149.5" x2="672" y2="149.5" stroke="var(--h-cherry)" stroke-width="2" stroke-dasharray="7 4"/>
<rect x="496" y="122.5" width="176" height="21" rx="10" fill="var(--h-cherry)"/>
<text x="584" y="137.5" text-anchor="middle" font-size="11" font-weight="600" fill="#ffffff">cut here, get 3 clusters</text>
<text x="340" y="20" text-anchor="middle" font-size="12" fill="var(--h-graphite)">Build the whole tree first. Choose the number of clusters afterwards, by deciding where to cut it.</text>
</svg>

The height of each join is how far apart the two merged groups were. Tall joins
mean you merged two things that were not very similar, so the long vertical
stretches in the tree tell you where the natural breaks are.

```python
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

Z = linkage(X_scaled, method="ward")
labels = fcluster(Z, t=3, criterion="maxclust")
```

`method="ward"` merges the pair that increases within-cluster variance least.
It is the closest relative of k-means in this family and the sensible default.
`"average"` and `"complete"` are worth trying when your clusters are not round.

The cost is that it compares every pair of rows, so memory and time grow with
the square of the number of rows. Below about ten thousand rows this is fine.
Above that, sample your data or use k-means.

## When the shapes are wrong: DBSCAN

DBSCAN takes a completely different angle. Instead of asking which centre is
nearest, it asks where the points are packed densely. A cluster is a region
where enough points sit within a small radius of each other, and the cluster
grows outward as long as the density holds up. Points in no dense region are
labelled as noise rather than forced into a cluster.

That gives it two properties nothing else here has. It finds clusters of any
shape, including the two moons that defeated k-means, and it works out the
number of clusters itself from the density you specify.

```python
from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.5, min_samples=5).fit(X_scaled)
print((db.labels_ == -1).sum(), "points labelled as noise")
```

`eps` is the radius and `min_samples` is how many neighbours within that radius
make a point part of a dense region. You have traded choosing k for choosing
`eps`, which is not obviously easier, and DBSCAN is sensitive to it. Too small
and everything becomes noise. Too large and everything becomes one cluster.

!!! warning "DBSCAN and many columns"
    Density stops meaning much as the number of columns grows, because in high
    dimensions every point is roughly equally far from every other point. Use
    DBSCAN on a handful of columns, or reduce the dimensions first. The next
    page is about how to do that.

### Which one to reach for

| Situation | Reach for |
|---|---|
| Round-ish groups, you have a k in mind, many rows | k-means |
| Overlapping or tilted groups, you want confidence per row | Gaussian mixture |
| You want to compare different numbers of clusters properly | Gaussian mixture, and read the BIC |
| You do not want to commit to k before looking | Hierarchical, then cut the tree |
| Odd shapes, or outliers you want excluded rather than absorbed | DBSCAN |
| Many columns | Reduce dimensions first, then any of the above |

## Is any of it real?

Now the part that matters. You have a grouping. The previous page showed that
you would also have a grouping if your data were pure noise, so the existence
of one proves nothing.

The strongest check you can run inside your notebook is stability. The logic is
simple. If a group is a real feature of the population, then a random 80 per
cent of your rows should contain it too, and clustering that sample should
recover it. If the group only exists because of where the centroids happened to
land, a different sample will produce something different.

<svg viewBox="0 0 680 446" role="img" aria-labelledby="c7-title c7-desc" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="c7-title">The stability check</title>
<desc id="c7-desc">Each row shows one twelve column dataset clustered twice, on two different eighty per cent samples of it, and plotted using its first two columns. In the top row the data has three real groups and both runs recover the same three, with an agreement of 1.00 out of one. In the bottom row the data is uniform noise and the two runs carve it up differently, with an agreement of only 0.15. Structure that is really in the data survives being resampled. Structure the algorithm invented does not.</desc>
<text x="5" y="48" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">Three real groups</text>
<rect x="478" y="33" width="202" height="21" rx="10" fill="var(--h-cherry)" stroke="none"/>
<text x="579" y="48" text-anchor="middle" font-size="11" font-weight="600" fill="#ffffff">the two runs agree 1.00 of 1.00</text>
<rect x="5" y="58" width="306" height="146" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="15" y="195" font-size="9.8" fill="var(--h-space)">80% sample number 1</text>
<circle cx="136.0" cy="152.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="137.8" cy="148.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="129.1" cy="160.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="111.4" cy="176.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="128.2" cy="150.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="135.4" cy="145.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="138.9" cy="154.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="113.1" cy="152.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="117.9" cy="159.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="126.9" cy="130.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="131.7" cy="156.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="139.3" cy="176.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="140.1" cy="158.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="109.4" cy="161.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="138.3" cy="156.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="132.0" cy="158.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="141.0" cy="159.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="140.6" cy="158.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="140.7" cy="149.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="120.5" cy="148.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="113.2" cy="142.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="147.1" cy="158.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="128.0" cy="145.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="109.8" cy="148.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="126.9" cy="144.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="142.9" cy="188.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="108.7" cy="162.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="122.1" cy="168.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="130.8" cy="163.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="139.1" cy="142.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="134.7" cy="165.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="116.4" cy="150.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="122.8" cy="146.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="151.8" cy="124.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="130.2" cy="165.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="131.2" cy="166.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="99.2" cy="148.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="115.8" cy="151.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="162.1" cy="147.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="96.8" cy="159.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="127.3" cy="149.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="130.3" cy="150.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="107.4" cy="164.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="150.8" cy="146.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="115.9" cy="167.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="133.4" cy="160.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="119.4" cy="165.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="157.9" cy="144.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="129.4" cy="166.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="178.1" cy="144.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="197.8" cy="148.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="178.2" cy="171.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="162.5" cy="138.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="211.0" cy="136.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="204.9" cy="141.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="213.0" cy="157.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="173.7" cy="127.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="195.2" cy="148.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="196.2" cy="167.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="170.3" cy="165.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="219.2" cy="142.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="187.1" cy="147.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="190.6" cy="148.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="193.7" cy="160.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="188.8" cy="138.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="207.0" cy="158.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="174.4" cy="165.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="194.9" cy="141.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="204.0" cy="153.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="202.7" cy="150.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="179.6" cy="139.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="196.0" cy="145.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="199.6" cy="142.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="195.5" cy="125.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="194.5" cy="137.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="187.3" cy="132.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="195.7" cy="155.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="209.5" cy="159.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="186.0" cy="137.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="185.6" cy="136.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="192.0" cy="149.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="214.0" cy="133.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="191.6" cy="133.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="186.9" cy="163.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="187.0" cy="129.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="187.7" cy="136.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="179.6" cy="173.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="207.7" cy="154.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="190.3" cy="125.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="188.2" cy="157.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="202.8" cy="135.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="212.8" cy="143.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="206.3" cy="161.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="189.9" cy="152.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="193.2" cy="154.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="216.4" cy="160.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="211.6" cy="149.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="143.7" cy="76.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="141.3" cy="106.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="156.4" cy="76.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="173.8" cy="115.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="130.6" cy="102.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="171.7" cy="93.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="172.6" cy="96.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="184.2" cy="85.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="165.8" cy="81.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="152.3" cy="114.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="160.0" cy="89.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="148.5" cy="98.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="142.8" cy="105.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="164.0" cy="94.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="162.5" cy="106.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="168.1" cy="82.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="148.9" cy="103.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="161.6" cy="96.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="177.5" cy="88.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="135.6" cy="120.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="174.3" cy="92.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="154.4" cy="72.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="139.2" cy="80.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="150.4" cy="90.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="186.2" cy="105.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="147.0" cy="86.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="159.8" cy="80.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="137.7" cy="118.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="131.3" cy="127.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="165.3" cy="97.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="145.1" cy="107.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="165.7" cy="97.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="157.9" cy="114.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="149.9" cy="98.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="148.6" cy="133.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="141.1" cy="107.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="152.8" cy="91.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="174.6" cy="94.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="164.7" cy="94.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="138.0" cy="98.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="147.6" cy="85.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="182.5" cy="89.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="175.8" cy="81.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="159.3" cy="86.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="163.3" cy="82.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="181.0" cy="102.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="189.3" cy="98.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="374" y="58" width="306" height="146" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="384" y="195" font-size="9.8" fill="var(--h-space)">80% sample number 2</text>
<circle cx="492.0" cy="153.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="505.0" cy="152.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="506.8" cy="148.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="480.4" cy="176.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="497.2" cy="150.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="504.4" cy="145.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="507.9" cy="154.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="482.1" cy="152.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="486.9" cy="159.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="495.9" cy="130.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="500.7" cy="156.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="509.1" cy="158.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="478.4" cy="161.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="496.6" cy="171.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="507.3" cy="156.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="509.6" cy="158.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="501.0" cy="158.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="509.6" cy="158.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="489.5" cy="148.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="482.2" cy="142.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="487.6" cy="163.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="497.0" cy="145.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="478.8" cy="148.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="504.2" cy="146.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="511.9" cy="188.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="477.7" cy="162.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="491.1" cy="168.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="508.1" cy="142.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="491.2" cy="169.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="503.7" cy="165.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="485.4" cy="150.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="491.8" cy="146.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="520.8" cy="124.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="515.0" cy="143.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="499.2" cy="165.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="484.8" cy="151.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="531.1" cy="147.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="496.3" cy="149.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="499.3" cy="150.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="476.4" cy="164.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="519.8" cy="146.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="484.9" cy="167.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="509.2" cy="144.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="504.5" cy="166.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="488.4" cy="165.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="526.9" cy="144.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="547.1" cy="144.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="547.2" cy="171.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="531.5" cy="138.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="580.0" cy="136.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="582.0" cy="157.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="539.9" cy="139.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="542.7" cy="127.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="564.2" cy="148.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="565.2" cy="167.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="588.2" cy="142.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="545.8" cy="149.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="547.3" cy="154.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="556.1" cy="147.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="559.6" cy="148.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="562.7" cy="160.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="571.8" cy="148.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="585.5" cy="141.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="557.8" cy="138.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="576.0" cy="158.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="543.4" cy="165.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="563.9" cy="141.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="573.0" cy="153.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="571.7" cy="150.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="568.6" cy="142.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="564.5" cy="125.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="563.5" cy="137.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="564.7" cy="155.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="563.5" cy="148.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="578.5" cy="159.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="555.0" cy="137.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="554.6" cy="136.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="555.6" cy="154.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="561.0" cy="149.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="583.0" cy="133.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="560.6" cy="133.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="555.9" cy="163.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="554.1" cy="132.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="556.0" cy="129.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="556.7" cy="136.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="548.6" cy="173.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="576.7" cy="154.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="560.9" cy="150.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="559.3" cy="125.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="557.2" cy="157.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="571.8" cy="135.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="575.3" cy="161.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="558.9" cy="152.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="562.2" cy="154.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="585.4" cy="160.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="580.6" cy="149.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="564.1" cy="142.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="536.0" cy="86.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="507.8" cy="105.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="510.3" cy="106.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="525.4" cy="76.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="534.5" cy="87.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="542.8" cy="115.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="531.0" cy="94.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="499.6" cy="102.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="541.6" cy="96.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="553.2" cy="85.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="529.0" cy="89.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="517.5" cy="98.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="543.0" cy="83.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="533.0" cy="94.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="534.6" cy="101.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="531.5" cy="106.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="537.1" cy="82.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="517.9" cy="103.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="549.5" cy="77.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="522.8" cy="102.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="529.4" cy="82.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="530.6" cy="96.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="546.5" cy="88.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="543.3" cy="92.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="523.4" cy="72.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="508.2" cy="80.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="515.6" cy="116.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="528.9" cy="102.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="519.4" cy="90.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="516.0" cy="86.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="528.8" cy="80.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="534.3" cy="97.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="514.1" cy="107.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="534.7" cy="97.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="526.9" cy="114.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="525.0" cy="125.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="518.9" cy="98.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="510.1" cy="107.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="521.8" cy="91.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="543.6" cy="94.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="533.7" cy="94.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="507.0" cy="98.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="516.6" cy="85.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="544.8" cy="81.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="528.3" cy="86.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="532.3" cy="82.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="558.3" cy="98.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<text x="5" y="250" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">Uniform noise, no groups at all</text>
<rect x="478" y="235" width="202" height="21" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="579" y="250" text-anchor="middle" font-size="11" font-weight="600" fill="var(--h-space)">the two runs agree 0.15 of 1.00</text>
<rect x="5" y="260" width="306" height="146" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="15" y="397" font-size="9.8" fill="var(--h-space)">80% sample number 1</text>
<circle cx="199.9" cy="276.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="180.3" cy="309.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="117.2" cy="375.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="142.2" cy="372.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="123.8" cy="347.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="184.2" cy="294.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="202.5" cy="379.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="215.2" cy="365.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="190.3" cy="315.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="130.0" cy="329.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="198.3" cy="274.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="141.9" cy="345.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="153.1" cy="290.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="112.5" cy="305.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="159.6" cy="343.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="209.0" cy="325.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="164.2" cy="350.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="213.7" cy="349.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="101.6" cy="388.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="166.6" cy="352.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="106.0" cy="326.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="213.1" cy="390.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="208.7" cy="297.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="120.4" cy="357.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="162.1" cy="338.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="107.7" cy="280.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="114.9" cy="282.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="191.5" cy="338.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="120.9" cy="358.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="171.7" cy="300.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="184.5" cy="341.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="194.3" cy="332.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="120.9" cy="330.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="104.9" cy="298.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="207.6" cy="352.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="154.9" cy="361.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="161.7" cy="344.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="136.1" cy="368.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="181.4" cy="381.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="179.5" cy="329.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="193.0" cy="321.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="176.6" cy="382.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="150.5" cy="296.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="202.7" cy="320.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="120.8" cy="388.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="155.3" cy="307.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="176.4" cy="351.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="179.1" cy="278.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="159.2" cy="315.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="153.1" cy="369.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="189.8" cy="351.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="184.6" cy="384.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="106.0" cy="326.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="137.6" cy="316.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="186.5" cy="357.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="167.6" cy="338.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="157.7" cy="385.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="103.7" cy="386.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="151.1" cy="347.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="208.9" cy="375.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="201.1" cy="301.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="192.2" cy="324.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="154.1" cy="359.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="193.4" cy="274.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="169.9" cy="380.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="121.0" cy="375.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="129.5" cy="368.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="143.8" cy="376.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="170.2" cy="359.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="150.7" cy="289.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="213.9" cy="362.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="117.6" cy="348.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="113.3" cy="349.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="172.3" cy="382.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="103.5" cy="285.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="158.0" cy="387.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="165.7" cy="369.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="165.0" cy="346.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="119.6" cy="377.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="101.8" cy="381.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="152.7" cy="313.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="193.3" cy="317.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="124.8" cy="304.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="143.8" cy="387.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="121.8" cy="344.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="143.1" cy="332.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="155.0" cy="325.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="179.4" cy="373.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="139.8" cy="304.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="188.9" cy="332.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="194.1" cy="386.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="207.2" cy="299.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="145.1" cy="297.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="104.9" cy="289.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="127.4" cy="366.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="107.8" cy="376.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="116.3" cy="304.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="215.2" cy="380.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="160.8" cy="302.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="210.9" cy="332.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="205.3" cy="373.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="116.1" cy="338.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="141.5" cy="342.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="136.7" cy="354.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="134.3" cy="359.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="213.7" cy="388.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="134.2" cy="340.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="139.9" cy="322.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="163.6" cy="333.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="128.4" cy="360.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="134.9" cy="274.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="174.1" cy="317.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="165.5" cy="295.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="137.2" cy="290.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="184.4" cy="350.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="173.8" cy="386.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="110.9" cy="357.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="125.5" cy="299.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="109.0" cy="371.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="117.5" cy="326.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="196.9" cy="385.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="107.5" cy="389.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="171.0" cy="344.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="107.1" cy="374.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="139.1" cy="356.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="137.4" cy="324.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="195.1" cy="318.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="178.1" cy="343.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="195.4" cy="296.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="210.2" cy="363.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="202.9" cy="383.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="149.5" cy="369.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="215.7" cy="275.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="146.8" cy="297.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="137.8" cy="353.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="163.3" cy="306.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="179.0" cy="311.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="216.0" cy="299.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="133.2" cy="365.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="105.5" cy="341.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="101.0" cy="330.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="172.8" cy="374.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="182.7" cy="375.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="159.8" cy="323.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<rect x="374" y="260" width="306" height="146" rx="10" fill="var(--h-surface)" stroke="var(--h-surface-line)"/>
<text x="384" y="397" font-size="9.8" fill="var(--h-space)">80% sample number 2</text>
<circle cx="543.7" cy="300.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="568.9" cy="276.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="549.3" cy="309.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="511.2" cy="372.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="492.8" cy="347.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="553.2" cy="294.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="571.5" cy="379.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="584.2" cy="365.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="559.3" cy="315.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="499.0" cy="329.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="567.3" cy="274.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="522.1" cy="290.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="481.5" cy="305.2" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="505.5" cy="388.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="528.6" cy="343.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="521.7" cy="349.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="578.0" cy="325.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="582.7" cy="349.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="535.6" cy="352.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="475.0" cy="326.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="517.2" cy="307.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="577.7" cy="297.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="489.4" cy="357.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="560.8" cy="333.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="476.7" cy="280.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="483.9" cy="282.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="560.5" cy="338.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="540.7" cy="300.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="507.5" cy="332.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="553.5" cy="341.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="563.3" cy="332.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="489.9" cy="330.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="473.9" cy="298.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="513.6" cy="336.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="576.6" cy="352.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="505.1" cy="368.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="550.4" cy="381.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="562.0" cy="321.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="545.6" cy="382.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="519.5" cy="296.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="571.7" cy="320.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="489.8" cy="388.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="536.9" cy="275.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="526.4" cy="313.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="545.4" cy="351.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="548.1" cy="278.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="522.1" cy="369.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="553.6" cy="384.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="475.0" cy="326.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="506.6" cy="316.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="536.6" cy="338.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="478.3" cy="344.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="526.7" cy="385.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="472.7" cy="386.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="520.1" cy="347.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="570.1" cy="301.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="481.9" cy="350.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="526.7" cy="332.0" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="561.2" cy="324.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="523.1" cy="359.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="562.4" cy="274.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="530.4" cy="377.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="564.6" cy="333.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="538.9" cy="380.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="490.0" cy="375.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="498.5" cy="368.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="512.8" cy="376.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="539.2" cy="359.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="519.7" cy="289.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="482.3" cy="349.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="541.3" cy="382.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="472.5" cy="285.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="534.7" cy="369.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="537.8" cy="274.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="534.0" cy="346.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="488.6" cy="377.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="470.8" cy="381.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="546.4" cy="323.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="521.7" cy="313.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="562.3" cy="317.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="493.8" cy="304.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="512.8" cy="387.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="552.8" cy="368.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="490.8" cy="344.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="512.1" cy="332.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="524.0" cy="325.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="548.4" cy="373.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="511.6" cy="326.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="508.8" cy="304.6" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="557.9" cy="332.3" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="563.1" cy="386.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="514.1" cy="297.8" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="473.9" cy="289.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="496.4" cy="366.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="476.8" cy="376.5" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="485.3" cy="304.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="574.3" cy="282.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="539.3" cy="299.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="492.6" cy="388.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="529.8" cy="302.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="579.9" cy="332.9" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="543.1" cy="278.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="574.3" cy="373.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="547.0" cy="280.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="485.1" cy="338.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="505.7" cy="354.7" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="503.3" cy="359.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="508.9" cy="322.3" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="532.6" cy="333.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="547.7" cy="329.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="503.9" cy="274.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="490.3" cy="381.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="543.1" cy="317.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="534.5" cy="295.7" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="506.2" cy="290.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="528.8" cy="274.8" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="492.2" cy="346.7" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="511.4" cy="366.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="553.4" cy="350.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="542.8" cy="386.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="494.5" cy="299.5" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="478.0" cy="371.6" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="486.5" cy="326.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="556.9" cy="284.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="520.7" cy="337.0" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="565.9" cy="385.9" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="540.0" cy="344.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="476.1" cy="374.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="564.1" cy="318.4" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="547.1" cy="343.4" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="564.4" cy="296.4" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="579.2" cy="363.8" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="523.9" cy="379.1" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="571.9" cy="383.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="584.7" cy="275.5" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="515.8" cy="297.6" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="506.8" cy="353.3" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="532.3" cy="306.0" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="548.0" cy="311.1" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<circle cx="585.0" cy="299.9" r="2.5" fill="var(--h-cherry)" opacity="0.85"/>
<circle cx="474.5" cy="341.2" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="470.0" cy="330.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="541.8" cy="374.1" r="2.5" fill="var(--h-cyan)" opacity="0.85"/>
<circle cx="528.8" cy="323.2" r="2.5" fill="var(--h-graphite)" opacity="0.85"/>
<text x="340" y="24" text-anchor="middle" font-size="11.5" fill="var(--h-space)">Twelve columns each, clustered on all twelve, drawn using the first two.</text>
<text x="340" y="430" text-anchor="middle" font-size="12" fill="var(--h-graphite)">Same question, asked twice. If the answer changes, you did not find a group. You found a seed.</text>
</svg>

Both datasets have twelve columns and 180 rows. The top one was built with three
groups, the bottom one is uniform noise. The two runs agree completely on the
real groups and barely at all on the noise. Across twelve repeats of this
experiment, the real data averaged 0.99 agreement and the noise averaged 0.15.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

n = len(X_scaled)

def sample_labels(seed):
    idx = np.sort(np.random.default_rng(seed).choice(n, int(n * 0.8), replace=False))
    return idx, KMeans(n_clusters=3, n_init=10, random_state=seed).fit_predict(X_scaled[idx])

scores = []
for trial in range(20):
    ia, la = sample_labels(1000 + 2 * trial)
    ib, lb = sample_labels(1001 + 2 * trial)
    shared = np.intersect1d(ia, ib)
    pa = {v: i for i, v in enumerate(ia)}
    pb = {v: i for i, v in enumerate(ib)}
    scores.append(adjusted_rand_score([la[pa[v]] for v in shared], [lb[pb[v]] for v in shared]))

print(round(float(np.mean(scores)), 2))
```

The adjusted Rand index compares two groupings of the same points without caring
what the clusters are numbered. It is 1 when they agree perfectly and around 0
when they agree no better than chance.

!!! warning "What stability does not prove"
    Stability catches one specific failure: clusters that depend on the
    particular rows you happened to collect. It does not prove groups exist.
    With only two columns, k-means slices a uniform square into roughly the
    same three wedges whatever points you give it, and the stability check
    reports high agreement on data with no groups in it at all. I measured
    around 0.95 on two-dimensional noise. The check gets sharper as the number
    of columns grows, which is fortunately where you will actually be using it.
    Treat a stable result as having passed a test it could have failed, not as
    a result that has been proven.

So the full sequence, in order of how much it is worth:

1. **Does it look like anything?** Plot it. Two columns at a time, or reduce
   to two dimensions first.
2. **Is it stable?** Re-run on subsamples and measure the agreement.
3. **Does somebody recognise it?** Show the cluster profiles to a person who
   knows the domain. They will tell you in one minute whether group 2 is a real
   kind of customer or a measurement artefact.
4. **Does it help?** Add the cluster label as a feature to a supervised model
   you can actually score, and see whether the score moves. This is the only
   check with a number in it that means anything.
## Reading the clusters

A column of numbers from 0 to 2 is not a finding. The result of a clustering is
what the groups are like, and you get that by grouping the original unscaled
data by the labels and looking at the averages.

```python
import pandas as pd

df["cluster"] = labels
profile = df.groupby("cluster").mean().round(1)
sizes = df["cluster"].value_counts().sort_index()

print(sizes)
print(profile)
```

Read it one column at a time and ask where the groups differ most. If every
column has roughly the same average in every cluster, you have three slices of
one population, whatever the silhouette score said. Something has to stand out
or there is nothing to report.

Then check the sizes. A clustering that returns 170 rows, 8 rows and 2 rows has
not found three segments. It has found one segment and ten unusual rows, and the
honest description says so.

Naming the groups is the last step and the only one that is not computation.
"High spend, short tenure, heavy support contact" is a description you can
defend because every part of it is in the profile table. "At-risk premium
customers" is a story, and the moment you write it down people will start
treating it as something the data said. It is fine to use the short name in a
presentation as long as the table is on the same slide.

!!! warning "The trap in naming"
    You will see what you were expecting. If you went in believing there are
    budget, mid-market and premium customers, you will find three clusters and
    one of them will look premium enough. Write down what you expect to find
    before you run anything, then compare. Where the result surprises you is
    where you have actually learned something.

## Common errors

??? failure "Every cluster has almost the same profile"
    Either there are no groups in this data, or the columns that would separate
    them are not in your table. Check stability. If the grouping is also
    unstable, report that you looked and found nothing, which is a legitimate
    result. If it is stable but uninformative, you may be clustering on columns
    that are all measuring the same underlying thing.

??? failure "One huge cluster and several tiny ones"
    Usually outliers. A few extreme rows pull centroids onto themselves and the
    rest of the data gets lumped together. Look at the small clusters directly.
    If they are data errors, fix them and re-run. If they are real but extreme,
    consider using a robust scaler, or treat the problem as anomaly detection
    rather than clustering.

??? failure "The clusters change every time I run it"
    If you did not set `random_state`, set it. If you did and they still change
    across subsamples, that instability is the finding, and it means the groups
    are not there. Do not run it twenty times and keep the one you liked.

??? failure "The result is dominated by one column"
    You did not scale, or you scaled but left an ID, a row index, or a date
    stored as a large integer in the feature matrix. Print the columns you are
    passing in and read the list.

??? failure "I have 50 columns and every point is the same distance from every other"
    This is the curse of dimensionality and it is not a bug in your code.
    Distance stops discriminating in high dimensions. Reduce the columns first.
    That is the subject of the next page.

??? failure "Silhouette score says k = 2 but I need five segments for the campaign"
    These are different questions. The score measures whether the geometry
    supports five groups. The campaign needs five actionable buckets. If the
    geometry does not support five, say so, and let the business decide whether
    to split a real cluster into useful pieces. Splitting a cluster for a
    business reason is allowed. Claiming the data showed five groups is not.

## Check yourself

Take any table with several numeric columns and no target. The penguins
dataset works, so does anything you have from an earlier project.

1. Cluster it without scaling, then with scaling, and count how many rows
   changed group. If the number is small, check whether your columns were
   already in comparable units.
2. Compute inertia, silhouette and BIC for k from 2 to 8. Write down what each
   one suggests and whether they agree.
3. Run the stability check at your chosen k and report the average agreement.
4. Print the cluster profile and write one honest sentence describing each
   group, using only numbers that appear in the table.
5. Change `random_state` and repeat step 4. If your sentences change, go back
   to step 3 and believe what it told you.

You are done when you can say "there are k groups in this data, here is what
distinguishes them, and here is the evidence they are not an artefact" without
anything in that sentence being a guess.

## Quick reference

| Task | Code |
|---|---|
| Scale, then cluster | `make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=0))` |
| Cluster centres | `km.cluster_centers_` |
| Total squared distance | `km.inertia_` |
| Soft assignment | `GaussianMixture(n_components=3, random_state=0).fit(X).predict_proba(X)` |
| Compare models properly | `gm.bic(X)`, lower is better |
| Silhouette | `silhouette_score(X, labels)` |
| Tree, then cut it | `linkage(X, method="ward")`, then `fcluster(Z, t=3, criterion="maxclust")` |
| Density-based, finds its own k | `DBSCAN(eps=0.5, min_samples=5)` |
| Compare two groupings | `adjusted_rand_score(labels_a, labels_b)` |
| Profile the clusters | `df.groupby("cluster").mean()` |

## Questions to sit with

1. Scaling changed the group of half the customers in the first diagram. If a
   preprocessing choice can change half your conclusions, what else in your
   pipeline has that much power, and how would you find out?
2. k-means forces every point into a cluster. DBSCAN is allowed to say a point
   belongs to nothing. Which of those is a better description of a population
   of customers, and what does your answer imply about which method you should
   reach for first?
3. BIC picked the wrong number of components on data where I knew the answer.
   Given that, what is BIC still good for, and what would you have to add to it
   before you trusted a k you had not chosen yourself?
4. The stability check reported 0.95 agreement on two-dimensional noise with no
   groups in it. A check that passes on data with no structure is a check you
   can fail to learn anything from. What would you tell a colleague who shows
   you a stable clustering as their main piece of evidence?
5. Naming a cluster converts a table of averages into something people repeat
   in meetings. Once "at-risk premium customers" exists as a phrase, who is
   responsible for the decisions made about those people, and what should you
   have written down to protect them?

## Next

Clustering struggles when you have many columns, and so does everything else.
The last page of this trimester is about getting rid of columns without getting
rid of the information in them.

[Dimensionality Reduction](dimensionality-reduction.md){ .h-button }

Worth your time: the
[scikit-learn clustering comparison](https://scikit-learn.org/stable/auto_examples/cluster/plot_cluster_comparison.html)
runs ten algorithms on the same six awkward datasets in one chart. Spend five
minutes with it and you will recognise most of the failure modes on this page.
