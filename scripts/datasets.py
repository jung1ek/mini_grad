from datasets import load_dataset

dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

for split in dataset.keys():
    filename = f"./data/wikitext2_raw_{split}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        for example in dataset[split]:
            f.write(example["text"] + "\n")
    print(f"saved {split} split to {filename}")

# list of input files
input_files = [
    "wikitext2_raw_train.txt",
    "wikitext2_raw_validation.txt",
    "wikitext2_raw_test.txt",
]
output_file = "wikitext2.txt"


# open the output file in write node
with open(f"data/{output_file}", "w", encoding="utf-8") as outfile:
    for file in input_files:
        with open(f"./data/{file}", "r", encoding="utf-8") as infile:
            outfile.write(infile.read() + "\n")

print(f"all files merged into {output_file}")
