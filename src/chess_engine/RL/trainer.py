import tensorflow as tf, pathlib
from .config import TrainConfig
from .model import make_policy_value_net, PVConfig
from .dataset import make_tf_dataset

def train_once(cfg=TrainConfig()):
    model = make_policy_value_net(PVConfig())  # returns keras.Model with outputs (logits_4096, value)
    opt = tf.keras.optimizers.AdamW(learning_rate=cfg.lr, weight_decay=cfg.weight_decay)

    @tf.function
    def step(batch):
        (planes, mask, pi), z = batch
        with tf.GradientTape() as tape:
            logits, v = model([planes, mask], training=True)
            # mask illegal moves before CE: set logits[mask==0] to large negative
            logits = logits + tf.math.log(tf.clip_by_value(mask, 1e-8, 1.0))
            policy_loss = tf.nn.softmax_cross_entropy_with_logits(labels=pi, logits=logits)
            value_loss = tf.keras.losses.mean_squared_error(z, tf.squeeze(v, -1))
            loss = tf.reduce_mean(policy_loss) + cfg.value_weight * tf.reduce_mean(value_loss) + tf.add_n(model.losses)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    ds = make_tf_dataset(pathlib.Path(__file__).resolve().parents[0]/"buffer", cfg.batch_size)
    for step_i, batch in enumerate(ds.take(cfg.updates_per_iter)):
        loss = step(batch)
        if step_i % 100 == 0:
            tf.print("step", step_i, "loss", loss)

    # save checkpoint
    ckpt = pathlib.Path(__file__).resolve().parents[0]/"checkpoints"/"pv_latest"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save(ckpt)