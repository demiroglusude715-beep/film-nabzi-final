import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:tflite_flutter_gdx_plus/tflite_flutter_gdx_plus.dart';

import 'text_preprocessor.dart';

class TokenImpact {
  final String token;
  final double delta; // positive means removing token lowered positive prob
  const TokenImpact({required this.token, required this.delta});
}

class SentimentAnalysis {
  final String originalText;
  final String cleanedText;
  final String lang;
  final double posProb;
  final String label; // 'Olumlu' | 'Olumsuz' | 'Kararsız'
  final double confidence;
  final List<String> pulseTokens;
  final List<double> pulseProbs;
  final List<TokenImpact> effectiveTokens;
  final bool ironyWarning;
  final String? ironyReason;
  final int latencyMs;

  const SentimentAnalysis({
    required this.originalText,
    required this.cleanedText,
    required this.lang,
    required this.posProb,
    required this.label,
    required this.confidence,
    required this.pulseTokens,
    required this.pulseProbs,
    required this.effectiveTokens,
    required this.ironyWarning,
    this.ironyReason,
    required this.latencyMs,
  });
}

class SentimentEngine {
  Interpreter? _interpreter;
  Map<String, int> _vocab = {};
  int maxLen = 200;
  int oovId = 1;
  int padId = 0;
  String truncation = 'post';
  double uncertainLow = 0.40;
  double uncertainHigh = 0.60;
  Map<String, dynamic> modelMetrics = {};
  bool _ready = false;

  bool get isReady => _ready;

  Future<void> init() async {
    if (_ready) return;
    final cfgStr = await rootBundle.loadString('assets/models/preprocessing_config.json');
    final cfg = jsonDecode(cfgStr) as Map<String, dynamic>;
    maxLen = (cfg['max_len'] as num?)?.toInt() ?? 200;
    oovId = (cfg['oov_id'] as num?)?.toInt() ?? 1;
    padId = (cfg['pad_id'] as num?)?.toInt() ?? 0;
    truncation = (cfg['truncation'] as String?) ?? 'post';
    uncertainLow = (cfg['uncertain_low'] as num?)?.toDouble() ?? 0.40;
    uncertainHigh = (cfg['uncertain_high'] as num?)?.toDouble() ?? 0.60;

    final vocabStr = await rootBundle.loadString('assets/models/vocab.json');
    final rawVocab = jsonDecode(vocabStr) as Map<String, dynamic>;
    _vocab = rawVocab.map((k, v) => MapEntry(k, (v as num).toInt()));

    try {
      final metricsStr = await rootBundle.loadString('assets/models/model_metrics.json');
      modelMetrics = jsonDecode(metricsStr) as Map<String, dynamic>;
    } catch (_) {
      modelMetrics = {};
    }

    _interpreter = await Interpreter.fromAsset('assets/models/film_nabzi_lstm_dynamic.tflite');
    _ready = true;
  }

  double _runIds(List<int> paddedIds) {
    final interpreter = _interpreter!;
    final input = [paddedIds];
    final output = List.generate(1, (_) => List.filled(1, 0.0));
    interpreter.run(input, output);
    return output[0][0].clamp(0.0, 1.0);
  }

  double predictProb(String text, {String lang = 'auto'}) {
    final tokens = TextPreprocessor.tokenize(text, lang: lang);
    if (tokens.isEmpty) return 0.5;
    final ids = TextPreprocessor.encodeTokens(
      tokens,
      _vocab,
      maxLen: maxLen,
      truncation: truncation,
      oovId: oovId,
      padId: padId,
    );
    return _runIds(ids);
  }

  String labelFromProb(double p) {
    if (p >= uncertainHigh) return 'Olumlu';
    if (p <= uncertainLow) return 'Olumsuz';
    return 'Kararsız';
  }

  static const Set<String> _praiseHints = {
    'harika', 'mükemmel', 'mukemmel', 'efsane', 'başyapıt', 'basyapit',
    'brilliant', 'masterpiece', 'amazing', 'great', 'oscar', 'süper', 'super',
  };
  static const Set<String> _negEmojiOrCue = {
    'emoji_vomit', 'emoji_poop', 'emoji_sleep', 'emoji_yawn', 'emoji_clown',
    'emoji_eye_roll', 'emoji_thumbs_down', 'emoji_angry', 'emoji_curse',
    'uyumak', 'uyku', 'boşa', 'bosa', 'geri',
  };

  (bool, String?) _detectIronyCue(List<String> tokens, List<double> pulseProbs) {
    final tSet = tokens.toSet();
    final hasPraise = tSet.any(_praiseHints.contains);
    final hasNegCue = tSet.any(_negEmojiOrCue.contains);
    if (hasPraise && hasNegCue) {
      return (true, 'Övgü sözcüğüyle birlikte olumsuz emoji veya alay ipucu algılandı.');
    }
    if (pulseProbs.length >= 4) {
      final mx = pulseProbs.reduce(math.max);
      final mn = pulseProbs.reduce(math.min);
      if ((mx - mn) >= 0.55) {
        return (true, 'Cümle içinde keskin duygu yön değişimi görüldü; ironi veya karışık görüş olabilir.');
      }
    }
    return (false, null);
  }

  SentimentAnalysis analyze(String rawText, {bool computeImpacts = true}) {
    final sw = Stopwatch()..start();
    final lang = TextPreprocessor.detectLanguage(rawText);
    final cleaned = TextPreprocessor.cleanText(rawText, lang: lang);
    final tokens = cleaned.isEmpty ? <String>[] : cleaned.split(' ');
    if (tokens.isEmpty) {
      sw.stop();
      return SentimentAnalysis(
        originalText: rawText,
        cleanedText: '',
        lang: 'unknown',
        posProb: 0.5,
        label: 'Kararsız',
        confidence: 0.5,
        pulseTokens: const [],
        pulseProbs: const [],
        effectiveTokens: const [],
        ironyWarning: false,
        latencyMs: sw.elapsedMilliseconds,
      );
    }

    final fullIds = TextPreprocessor.encodeTokens(
      tokens,
      _vocab,
      maxLen: maxLen,
      truncation: truncation,
      oovId: oovId,
      padId: padId,
    );
    final posProb = _runIds(fullIds);

    // Duygu nabzı: ilk 1, 2, ..., N kelime (performans için max 30 adım).
    final pulseCount = math.min(tokens.length, 30);
    final pulseTokens = tokens.sublist(0, pulseCount);
    final pulseProbs = <double>[];
    final prefixIds = List<int>.filled(maxLen, padId);
    for (var k = 0; k < pulseCount; k++) {
      prefixIds[k] = _vocab[pulseTokens[k]] ?? oovId;
      pulseProbs.add(_runIds(prefixIds));
    }

    // Kararı en çok etkileyen kelimeler (tek kelime çıkarma / occlusion).
    final impacts = <TokenImpact>[];
    if (computeImpacts) {
      final cap = math.min(tokens.length, 24);
      final seen = <String>{};
      for (var i = 0; i < cap; i++) {
        final tok = tokens[i];
        if (tok.length <= 1 || !seen.add(tok)) continue;
        final reduced = <String>[
          for (var j = 0; j < tokens.length; j++)
            if (j != i) tokens[j]
        ];
        final rIds = TextPreprocessor.encodeTokens(
          reduced,
          _vocab,
          maxLen: maxLen,
          truncation: truncation,
          oovId: oovId,
          padId: padId,
        );
        final delta = posProb - _runIds(rIds);
        impacts.add(TokenImpact(token: tok, delta: delta));
      }
      impacts.sort((a, b) => b.delta.abs().compareTo(a.delta.abs()));
    }

    final (ironyFlag, ironyMsg) = _detectIronyCue(tokens, pulseProbs);
    final label = labelFromProb(posProb);
    final conf = posProb >= 0.5 ? posProb : 1.0 - posProb;
    sw.stop();

    return SentimentAnalysis(
      originalText: rawText,
      cleanedText: cleaned,
      lang: lang,
      posProb: posProb,
      label: label,
      confidence: conf,
      pulseTokens: pulseTokens,
      pulseProbs: pulseProbs,
      effectiveTokens: impacts.take(8).toList(),
      ironyWarning: ironyFlag,
      ironyReason: ironyMsg,
      latencyMs: sw.elapsedMilliseconds,
    );
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _ready = false;
  }
}
