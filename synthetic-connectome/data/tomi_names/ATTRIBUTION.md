# ToMi (balanced story types)

From Le, Boureau and Nickel, "Revisiting the Evaluation of Theory of Mind through Question Answering",
EMNLP 2019 (https://github.com/facebookresearch/ToMi, file `tomi_balanced_story_types.zip`, `fb_all_*`).
Licensed CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use, with attribution.

`en-10k/qa22_tomi_train.txt` = fb_all_train.txt, `en/qa22_tomi_test.txt` = fb_all_test.txt, unchanged; each `.trace`
gives every question's question type and story type. `../tomi_names/` is the same data with the 12 agent names
VEGA's reader never read replaced by names it knows (Nathan->Mary, Ethan->John, Aria->Sandra, Jayden->Daniel,
Isla->Emma, Liam->Anna, Aiden->Jane, Mila->Sarah, Mia->Alice, Ava->Tom, Chloe->George, Logan->Henry),
because unknown words share one word unit and Nathan/Ethan and Aiden/Jayden would look identical to it.
