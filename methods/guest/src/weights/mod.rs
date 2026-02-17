// Auto-generated weight files for SmolLM2-135M
pub const WEIGHT_SCALE: i32 = 64;
pub const ACT_SCALE: i32 = 256;
// Combined scale shift: weight_scale * act_scale = 16384
// To get back to act_scale: >> log2(64) = >> 6
pub const WEIGHT_SHIFT: i32 = 6;

pub const HIDDEN_SIZE: usize = 576;
pub const INTERMEDIATE_SIZE: usize = 1536;
pub const NUM_HEADS: usize = 9;
pub const NUM_KV_HEADS: usize = 3;
pub const HEAD_DIM: usize = 64;
pub const VOCAB_SIZE: usize = 49152;
pub const NUM_LAYERS: usize = 30;
pub const MAX_SEQ_LEN: usize = 8192;

pub mod embed;
pub mod layer0;
pub mod layer1;
pub mod layer2;
pub mod layer3;
pub mod layer4;
pub mod layer5;
pub mod layer6;
pub mod layer7;
pub mod layer8;
pub mod layer9;
pub mod layer10;
pub mod layer11;
pub mod layer12;
pub mod layer13;
pub mod layer14;
pub mod layer15;
pub mod layer16;
pub mod layer17;
pub mod layer18;
pub mod layer19;
pub mod layer20;
pub mod layer21;
pub mod layer22;
pub mod layer23;
pub mod layer24;
pub mod layer25;
pub mod layer26;
pub mod layer27;
pub mod layer28;
pub mod layer29;
pub mod norm;
