**Basalt-RTX40 v0.3.15 is here: Muse Glimmer 1.5 30B support, upstream 0.10.0, and 16 GB IQ3_S and STQ packs.**

## Highlights

- **Muse Glimmer 1.5 30B**: dense 30B model with text, images and video, DFlash 2 drafting, NVFP4 packs and the four-tier dense STQ (`PAIR1`) pack lineup.
- **Muse on 16 GB cards**: native IQ3_S GGUF conversion supports text-only and text + vision packs (`--vision-from`), with layer streaming and mapped embeddings. Ready-made 16 GB packs: [normal](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-IQ3_S-Basalt-RTX40) and [uncensored](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S-Basalt-RTX40), each with text-only and text + vision files.
- **Upstream 0.10.0 sync**: 56 upstream commits including Muse Glimmer 1.5, faster Mistral 5 attention and drafting, Responses API thinking fixes, tool-call fixes, multi-card peer improvements and many server and model fixes.
- **Ada fixes**: the STQ prompt path stays on the FP16 kernels and the MXFP8 block-scaled path is gated to sm_100+.

## Performance

The README performance tables remain the verified v0.3.13 measurements and will be refreshed in a follow-up update. No new speed numbers are claimed in this release.

## Notes

- Packs and configs are unchanged; `basalt serve PACK` runs Muse Glimmer 1.5 30B packs.
- Docs: `docs/models/museglimmer.md` covers NVFP4, STQ and IQ3_S conversion.

**Basalt-RTX40 v0.3.15**
