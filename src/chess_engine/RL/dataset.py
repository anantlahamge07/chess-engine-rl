import numpy as np, tensorflow as tf, pathlib, itertools

def load_npz_batch(paths):
    # return stacked tensors
    arrays = [np.load(p) for p in paths]
    planes = np.concatenate([a["planes"] for a in arrays], 0)
    mask   = np.concatenate([a["mask"]   for a in arrays], 0)
    pi     = np.concatenate([a["pi"]     for a in arrays], 0)
    z      = np.concatenate([a["z"]      for a in arrays], 0)
    return planes, mask, pi, z

def make_tf_dataset(buffer_root: pathlib.Path, batch: int):
    files = list(buffer_root.glob("game_*.npz"))
    def gen():
        for p in itertools.cycle(files):
            data = np.load(p)
            for i in range(len(data["z"])):
                yield (data["planes"][i], data["mask"][i], data["pi"][i]), data["z"][i]
    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            (tf.TensorSpec((None,8,8), tf.float32), tf.TensorSpec((4096,), tf.float32), tf.TensorSpec((4096,), tf.float32)),
            tf.TensorSpec((), tf.float32)
        )
    )
    ds = ds.shuffle(8192).batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds