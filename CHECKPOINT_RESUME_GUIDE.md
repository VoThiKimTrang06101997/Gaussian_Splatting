# Persistent checkpoint and resume

Google Drive roots:

- `/content/drive/MyDrive/Viettel_AI_Race/Gaussian_Splatting/Checkpoint/`
- `/content/drive/MyDrive/Viettel_AI_Race/Gaussian_Splatting/Results/`

For each experiment and scene, GraphDeco writes `chkpnt<iteration>.pth`
directly to Drive. The default interval is 1,000 iterations.

After a Colab disconnect:

1. Reconnect GPU and run the notebook again.
2. Keep `EXPERIMENT` unchanged.
3. Keep `CLEAN_EXPERIMENT = False`.
4. The pipeline finds the largest `chkpnt*.pth` and passes it to
   `train.py --start_checkpoint`.
5. Completed scenes are skipped; incomplete scenes continue.

Do not set `CLEAN_EXPERIMENT=True` unless you intentionally want to delete
the experiment checkpoints and start over.
