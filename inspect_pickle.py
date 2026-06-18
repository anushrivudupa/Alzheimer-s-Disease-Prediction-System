import pickletools

with open("model_multi.pkl", "rb") as f:
    data = f.read()

for op, arg, pos in pickletools.genops(data):
    if "sklearn" in str(arg) or "_loss" in str(arg):
        print(arg)
