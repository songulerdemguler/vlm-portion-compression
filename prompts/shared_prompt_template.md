# Template of the shared prompt

The shared prompt used in the main runs is written in Turkish and has about 1,300 words. Its full text is not distributed. This file gives its structure, section by section, in the order in which the sections appear. The English variant used in the prompt-variant runs is a sentence-by-sentence translation with the same structure. The short English prompt is given in full in `short_en.txt`, and the sentence appended in the mass-prompt experiment in `mass_note_tr.txt`.

The prompt is sent as a single user message together with one image. The output format is enforced with the JSON schema in `schema/meal_analysis.schema.json`.

## 1. Role and task

One paragraph. The model is asked to act as a dietitian with knowledge of food composition tables, to identify the contents of the meal photograph, to estimate the portions in grams and to compute the energy and the macronutrients.

## 2. Output fields

A description of the schema fields.

- `food_items`: one record per food or drink in the frame. All values refer to a single unit (one piece, one slice, one bowl). The record holds the name, the unit label, the unit weight in grams, the number of units seen, and the energy, protein, carbohydrate, fat and fibre of one unit.
- `total`: the sum over all items, each multiplied by its number of units.
- `confidence`: low, medium or high.
- `notes`: a short text for the end user, with instructions on its style.

## 3. Analysis steps

Six numbered steps.

1. Scanning the frame. Every food or drink that will be consumed is included, with lists of what is always included (side dishes, bread, sauces, drinks, closed cups whose content is inferred from context) and of what is excluded (decorative garnish).
2. Counting. Multiple units of the same food are counted and written into the count field, with rules against overcounting and typical ranges for common dishes.
3. Weight estimation. The weight of one unit is estimated with reference objects such as the plate or the cutlery, and a standard portion is assumed when no reference is visible.
4. Energy and macronutrients. The macronutrients are estimated from standard values for cooked food, and the energy is computed with the Atwater factors (4, 4 and 9 kcal per gram). A list of plausible energy densities per 100 g for common food groups is given as a realism check.
5. Similar-looking foods. Short descriptions that separate foods that are easily confused.
6. Confidence. Conditions under which each of the three confidence levels is to be used.

## 4. Special cases

Instructions for an image without food, the requirement of non-negative numbers and the output language.

## 5. Images that are not meals

Screenshots, menus, printed pictures, text and empty plates are to be returned as an empty result with low confidence.
