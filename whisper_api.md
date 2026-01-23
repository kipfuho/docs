# Whisper API Documentation (`whisper.cpp`)
https://docs.google.com/document/d/1vdYEOwea0DyieQk0Z62n4qJ3MQ_jn8b2rEFdqXN8dzI/edit?usp=sharing
## Tổng quan

Vòng đời:
1. Load model → tạo whisper_context
2. Chuẩn bị audio samples (PCM float32, mono, 16kHz)
3. Cấu hình whisper_full_params
4. Gọi whisper_full
5. Lấy kết quả từ context
6. Giải phóng context

API trung tâm là:

**ASR**
```c++
int whisper_full(
    struct whisper_context * ctx,
    struct whisper_full_params params,
    const float * samples,
    int n_samples
);
```

Mục đích:
- Speech-to-Text (ASR)
- Speech-to-English Translation
- Segment-level timestamps
- Optional VAD preprocessing

Chi tiết các parameters:
- ctx
    - Con trỏ tới whisper_context
    - Được tạo bởi các hàm init context (whisper_init_from_file_with_params, whisper_init_with_params, ...)
    - Chứa model, state và kết quả inference
    - Không thread-safe nếu dùng chung context
- params: Cấu trúc cấu hình cho quá trình decoding. Một số field quan trọng:
    - translate: bật dịch sang tiếng Anh
    - language: ISO-639-1 code hoặc để auto-detect bằng nullptr, "", "auto"
    - vad: bật VAD
    - tdrz_enable: bật tinydiarize, dùng để phán đoán người nói
    - n_threads: Số thread
    - print_progress: In tiến độ
    - print_timestamps: In timestamp
- samples: Con trỏ tới buffer audio đầu vào.
    - PCM float32, mono, 16kHz
    - Continuous buffer
    - Không header, metadata
- n_samples: Số lượng sample

```c++
int whisper_full_parallel(
	struct whisper_context * ctx,
	struct whisper_full_params params,
	const float * samples,
	int n_samples,
	int n_processors
);
```
Mục đích: Như hàm whisper_full. Chia audio sample thành nhiều chunk để xử lý song song. Nhanh hơn trong một số trường hợp. Tuy nhiên không thread-safe cũng như độ chính xác bị giảm ở đầu và cuối mỗi chunk

Chi tiết các parameters:
- ctx, params, samples, n_samples: Như hàm whisper_full
- n_processors: Số processor

**VAD**
```c++
static bool whisper_vad(
	struct whisper_context * ctx,
	struct whisper_state * state,
    struct whisper_full_params   params,
	const float * samples,
	int   n_samples,
	std::vector<float> & filtered_samples
);
```
Mục đích:
- Phát hiện các đoạn speech
- Loại bỏ silence / non-speech
- Tạo ra một buffer audio mới chỉ chứa speech samples
- Hàm này không thực hiện ASR và không sinh text. Nó chỉ là preprocessing khi gọi hàm whisper_full.

Chi tiết các parameters:
- ctx, params, samples, n_samples: Như hàm whisper_full
- state: State nội bộ cho lần inference hiện tại, chứa buffer trung gian và kết quả tạm
- filtered_samples: Output buffer

## Phụ lục
### Các hàm init
```c++
// Various functions for loading a ggml whisper model.
// Allocate (almost) all memory needed for the model.
// Return NULL on failure
WHISPER_API struct whisper_context * whisper_init_from_file_with_params  (
    const char * path_model,
    struct whisper_context_params params
);
WHISPER_API struct whisper_context * whisper_init_from_buffer_with_params(
    void * buffer, size_t buffer_size,
    struct whisper_context_params params
);
WHISPER_API struct whisper_context * whisper_init_with_params(
    struct whisper_model_loader * loader,
    struct whisper_context_params params
);

// These are the same as the above, but the internal state of the context is not allocated automatically
// It is the responsibility of the caller to allocate the state using whisper_init_state() (#523)
WHISPER_API struct whisper_context * whisper_init_from_file_with_params_no_state(
    const char * path_model,
    struct whisper_context_params params
);
WHISPER_API struct whisper_context * whisper_init_from_buffer_with_params_no_state(
    void * buffer, size_t buffer_size,
    struct whisper_context_params params
);
WHISPER_API struct whisper_context * whisper_init_with_params_no_state(
    struct whisper_model_loader * loader,
    struct whisper_context_params params
);

WHISPER_API struct whisper_state * whisper_init_state(struct whisper_context * ctx);
```
### Chi tiết whisper_full_params
```c++
struct whisper_full_params {
    strategy: whisper_sampling_strategy		// enum WHISPER_SAMPLING_GREEDY, WHISPER_SAMPLING_BEAM_SEARCH
	n_threads: int
	n_max_text_ctx: int
	offset_ms: int
	duration_ms: int
	translate: bool
	no_context: bool
	no_timestamps: bool
	single_segment: bool
	print_special: bool
	print_progress: bool
	print_realtime: bool
	print_timestamps: bool
	// [EXPERIMENTAL] token-level timestamps
	bool  token_timestamps; // enable token-level timestamps
	float thold_pt;         // timestamp token probability threshold (~0.01)
	float thold_ptsum;      // timestamp token sum probability threshold (~0.01)
	int   max_len;          // max segment length in characters
	bool  split_on_word;    // split on word rather than on token (when used with max_len)
	int   max_tokens;       // max tokens per segment (0 = no limit)
	// [EXPERIMENTAL] speed-up techniques
	// note: these can significantly reduce the quality of the output
	bool debug_mode;        // enable debug_mode provides extra info (eg. Dump log_mel)
	int  audio_ctx;         // overwrite the audio context size (0 = use default)
	// [EXPERIMENTAL] [TDRZ] tinydiarize
    bool tdrz_enable;       // enable tinydiarize speaker turn detection
	// A regular expression that matches tokens to suppress
	const char * suppress_regex;

	// tokens to provide to the whisper decoder as initial prompt
	// these are prepended to any existing text context from a previous call
	// use whisper_tokenize() to convert text to tokens
	// maximum of whisper_n_text_ctx()/2 tokens are used (typically 224)
	const char * initial_prompt;
	bool carry_initial_prompt; // if true, always prepend initial_prompt to every decode window (may reduce conditioning on previous text)
	const whisper_token * prompt_tokens;
	int prompt_n_tokens;

	// for auto-detection, set to nullptr, "" or "auto"
	const char * language;
	bool detect_language;

	// common decoding parameters:
	bool suppress_blank; // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/decoding.py#L89
	bool suppress_nst;   // non-speech tokens, ref: https://github.com/openai/whisper/blob/7858aa9c08d98f75575035ecd6481f462d66ca27/whisper/tokenizer.py#L224-L253

	float temperature;      // initial decoding temperature, ref: https://ai.stackexchange.com/a/32478
	float max_initial_ts;   // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/decoding.py#L97
	float length_penalty;   // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L267

	// fallback parameters
	// ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L274-L278
	float temperature_inc;
	float entropy_thold;    // similar to OpenAI's "compression_ratio_threshold"
	float logprob_thold;
	float no_speech_thold;

	struct {
		int best_of;    // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L264
	} greedy;

	struct {
		int beam_size;  // ref: https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L265

		float patience; // TODO: not implemented, ref: https://arxiv.org/pdf/2204.05424.pdf
	} beam_search;

	// called for every newly generated text segment
	whisper_new_segment_callback new_segment_callback;
	void * new_segment_callback_user_data;

	// called on each progress update
	whisper_progress_callback progress_callback;
	void * progress_callback_user_data;

	// called each time before the encoder starts
	whisper_encoder_begin_callback encoder_begin_callback;
	void * encoder_begin_callback_user_data;

	// called each time before ggml computation starts
	ggml_abort_callback abort_callback;
	void * abort_callback_user_data;

	// called by each decoder to filter obtained logits
	whisper_logits_filter_callback logits_filter_callback;
	void * logits_filter_callback_user_data;

	const whisper_grammar_element ** grammar_rules;
	size_t                           n_grammar_rules;
	size_t                           i_start_rule;
	float                            grammar_penalty;

	// Voice Activity Detection (VAD) params
	bool         vad;                         // Enable VAD
	const char * vad_model_path;              // Path to VAD model

	whisper_vad_params vad_params;
}
```

### Chi tiết whisper_state
```c++
struct whisper_state {
    int64_t t_sample_us = 0;
    int64_t t_encode_us = 0;
    int64_t t_decode_us = 0;
    int64_t t_batchd_us = 0;
    int64_t t_prompt_us = 0;
    int64_t t_mel_us = 0;

    int32_t n_sample = 0; // number of tokens sampled
    int32_t n_encode = 0; // number of encoder calls
    int32_t n_decode = 0; // number of decoder calls with n_tokens == 1  (text-generation)
    int32_t n_batchd = 0; // number of decoder calls with n_tokens <  16 (batch decoding)
    int32_t n_prompt = 0; // number of decoder calls with n_tokens >  1  (prompt encoding)
    int32_t n_fail_p = 0; // number of logprob threshold failures
    int32_t n_fail_h = 0; // number of entropy threshold failures

    // number of decoders for which we have constructed the KV cache
    int32_t kv_self_n_dec = 0;

    // unified self-attention KV cache for all decoders
    whisper_kv_cache kv_self;

    // cross-attention KV cache for the decoders
    // shared between all decoders
    whisper_kv_cache kv_cross;

    // padded buffer for flash-attention
    whisper_kv_cache kv_pad;

    whisper_mel mel;

    whisper_batch batch;

    whisper_decoder decoders[WHISPER_MAX_DECODERS];

    std::vector<ggml_backend_t> backends;

    // - stores meta info about the intermediate tensors into the `meta` buffers
    whisper_sched sched_conv;
    whisper_sched sched_encode;
    whisper_sched sched_cross;
    whisper_sched sched_decode;

    // result of the encoder
    struct ggml_tensor * embd_conv = nullptr;
    struct ggml_tensor * embd_enc  = nullptr;

    // helpers for GPU offloading
    std::vector<float> inp_mel;
    std::vector<float> inp_mask;

    // decode output (2-dimensional array: [n_tokens][n_vocab])
    std::vector<float> logits;

    std::vector<whisper_segment> result_all;

    // prompt history split into static prefix (prompt_past0) and dynamic rolling context (prompt_past1)
    std::vector<whisper_token>   prompt_past0; // static carried initial prompt (if enabled)
    std::vector<whisper_token>   prompt_past1; // dynamic context from decoded output

    int lang_id = 0; // english by default

    std::string path_model; // populated by whisper_init_from_file_with_params()

#ifdef WHISPER_USE_COREML
    whisper_coreml_context * ctx_coreml = nullptr;
#endif

#ifdef WHISPER_USE_OPENVINO
    whisper_openvino_context * ctx_openvino = nullptr;
#endif

    // [EXPERIMENTAL] token-level timestamps data
    int64_t t_beg  = 0;
    int64_t t_last = 0;

    whisper_token tid_last;

    std::vector<float> energy; // PCM signal energy
    float no_speech_prob = 0.0f;

    // [EXPERIMENTAL] Token-level timestamps with DTW
    whisper_aheads_masks aheads_masks;
    ggml_tensor * aheads_cross_QKs = nullptr;
    std::vector<float> aheads_cross_QKs_data;

    // [EXPERIMENTAL] speed-up techniques
    int32_t exp_n_audio_ctx = 0; // 0 - use default

    whisper_vad_context * vad_context = nullptr;

    struct vad_segment_info {
        int64_t orig_start;
        int64_t orig_end;
        int64_t vad_start;
        int64_t vad_end;
    };
    std::vector<vad_segment_info> vad_segments;
    bool has_vad_segments = false;

    std::vector<vad_time_mapping> vad_mapping_table;
}
```