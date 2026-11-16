import sys
print("probe start", flush=True)
try:
    from google.colab import drive
    drive.mount("/content/drive")
    import os
    print("MOUNT_OK", os.listdir("/content/drive"), flush=True)
    p = "/content/drive/MyDrive/molcasta_campaign"
    os.makedirs(p, exist_ok=True)
    with open(p + "/probe.txt", "w") as f:
        f.write("drive write ok\n")
    print("WRITE_OK", flush=True)
except Exception as e:
    print("MOUNT_FAIL", repr(e), flush=True)
print("probe end", flush=True)
