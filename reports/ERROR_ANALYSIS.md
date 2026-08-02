# Error Analysis

## Dominant failure modes

Strict structure is the release's main limitation. Only 22 of 204 selected-adapter outputs passed
the unchanged production schema, and 43 outputs were not parseable JSON. Common schema errors were:

- scalar `mass_range_g` values instead of `{min,max}` objects;
- omitted required component confidence, cooking method, ingredients, or mass range;
- omitted `fibre_g` in the optional direct-nutrition object;
- generated floating-point nutrition where the schema requires integers;
- root-level fields that belonged inside a food component;
- repetition that reached the generation limit and truncated JSON.

These are legitimate production failures; evaluation did not repair or post-process them away.
The schema checksum remains
`c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97`.

## Recognition and portion behavior

The adapter more than doubled component F1 (0.108 to 0.230) and reduced mass MAE by 14.04 g, but
recall remained only 0.139. Simple, visually distinct single-component examples were more reliable.
Mixed plates frequently collapsed many measured ingredients into one generic dish, repeated a
component, or assigned the learned 100 g default. Exact hidden ingredients in Nutrition5k are not
necessarily visible, so low recall must be interpreted alongside this annotation mismatch.

Non-food accuracy was 87.5%; one evaluated negative became an explicit food hallucination, while
other failures were malformed rather than confidently positive. Food acceptance improved from
72.22% to 76.67%, but grounded food rejection still occurred.

## Category limitations

Nutrition5k covers cafeteria foods, including salads, fruits, meats, pizza, breads, beverages, and
mixed plates, but the frozen set is not a balanced taxonomy benchmark. There is no licensed Indian
evaluation slice, so curry, biryani, and Indian-bread performance cannot be quantified. Hidden oil,
sauce, filling, density, and plate depth remain unobservable from one photograph. The model sometimes
named such hidden ingredients confidently despite having no supervised ingredient labels.

## Nutrition

Direct nutrition improved substantially but was still inaccurate. The database route suffered from
low name-lookup coverage and propagated identity and mass errors; it did not beat direct generation.
This is a falsifying result for the implemented v0.1 pipeline, not a reason to conceal the comparison.

The next scientifically justified work is schema-constrained decoding or schema-focused supervision,
better name normalization and database coverage, a legally cleared cuisine-diverse benchmark, and
calibration of portion uncertainty. More epochs on the same mixture are not justified by these data.
