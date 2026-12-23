import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;

import 'sentiment_engine.dart';
import 'text_preprocessor.dart';

class YouTubeCommentItem {
  final String text;
  final String author;
  final String votes;
  final String lang;
  final double posProb;
  final String sentiment;

  const YouTubeCommentItem({
    required this.text,
    required this.author,
    required this.votes,
    required this.lang,
    required this.posProb,
    required this.sentiment,
  });
}

class AspectScore {
  final String aspect;
  final int count;
  final double? posPct;
  const AspectScore({required this.aspect, required this.count, this.posPct});
}

class YouTubeAnalysisReport {
  final String title;
  final String videoId;
  final bool fromCache;
  final int rawCount;
  final int spamCount;
  final List<YouTubeCommentItem> comments;
  final Map<String, int> langCounts;
  final int posCount;
  final int negCount;
  final int uncertainCount;
  final String overallLabel;
  final List<AspectScore> filmKarnesi;

  const YouTubeAnalysisReport({
    required this.title,
    required this.videoId,
    required this.fromCache,
    required this.rawCount,
    required this.spamCount,
    required this.comments,
    required this.langCounts,
    required this.posCount,
    required this.negCount,
    required this.uncertainCount,
    required this.overallLabel,
    required this.filmKarnesi,
  });
}

class CachedDemoVideo {
  final String slug;
  final String label;
  final String assetPath;
  const CachedDemoVideo(this.slug, this.label, this.assetPath);
}

class YouTubeService {
  static const List<CachedDemoVideo> bundledDemos = [
    CachedDemoVideo('inception_en', 'Inception (2010) Fragman · EN', 'assets/youtube_cache/inception_en.json'),
    CachedDemoVideo('interstellar_en', 'Interstellar (2014) Fragman · EN', 'assets/youtube_cache/interstellar_en.json'),
    CachedDemoVideo('ayla_tr', 'Ayla (2017) Resmi Fragman · TR', 'assets/youtube_cache/ayla_tr.json'),
    CachedDemoVideo('gora_tr', 'G.O.R.A. Kesit · TR', 'assets/youtube_cache/gora_tr.json'),
  ];

  static final RegExp _videoIdRe = RegExp(r'^[A-Za-z0-9_-]{11}$');
  static final RegExp _urlSpamRe = RegExp(r'https?://\S+|www\.\S+', caseSensitive: false);
  static final RegExp _promoSpamRe = RegExp(r'\b(sub4sub|abone\s*ol|çekiliş|cekilis|whatsapp|telegram)\b', caseSensitive: false);

  static const Map<String, List<String>> _aspectKeywords = {
    'Oyunculuk': ['oyunculuk', 'oyuncu', 'performans', 'karakter', 'acting', 'actor', 'actress', 'cast'],
    'Senaryo': ['senaryo', 'hikaye', 'kurgu', 'sonu', 'final', 'story', 'plot', 'script', 'ending'],
    'Müzik': ['müzik', 'muzik', 'soundtrack', 'şarkı', 'music', 'score', 'song'],
    'Görsellik': ['görsel', 'gorsel', 'efekt', 'çekim', 'sinematografi', 'visual', 'cgi', 'cinematography'],
  };

  static String extractVideoId(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty) {
      throw const FormatException('Lütfen bir YouTube bağlantısı girin.');
    }
    if (_videoIdRe.hasMatch(trimmed)) return trimmed;
    final uri = Uri.tryParse(trimmed.contains('://') ? trimmed : 'https://$trimmed');
    if (uri == null || uri.host.isEmpty) {
      throw const FormatException('Geçersiz YouTube bağlantısı.');
    }
    var host = uri.host.toLowerCase();
    if (host.startsWith('www.')) host = host.substring(4);
    if (host.startsWith('m.')) host = host.substring(2);

    String? id;
    if (host == 'youtu.be' && uri.pathSegments.isNotEmpty) {
      id = uri.pathSegments.first;
    } else if (host == 'youtube.com' || host == 'youtube-nocookie.com') {
      if (uri.path == '/watch') {
        id = uri.queryParameters['v'];
      } else if (uri.pathSegments.length >= 2 &&
          const {'shorts', 'embed', 'live'}.contains(uri.pathSegments.first)) {
        id = uri.pathSegments[1];
      }
    }
    if (id == null || !_videoIdRe.hasMatch(id)) {
      throw const FormatException('watch, youtu.be veya shorts formatında geçerli bir link girin.');
    }
    return id;
  }

  static bool _isSpam(String text) {
    final t = text.trim();
    if (t.length < 3) return true;
    if (_urlSpamRe.hasMatch(t) || _promoSpamRe.hasMatch(t)) return true;
    return false;
  }

  /// Fetches live comments directly from YouTube's public web/Innertube endpoint
  /// (keyless academic prototype) and scores EVERY comment offline via LiteRT.
  Future<YouTubeAnalysisReport> fetchAndAnalyzeLive(
    String urlOrId,
    SentimentEngine engine, {
    int limit = 80,
  }) async {
    final videoId = extractVideoId(urlOrId);
    final rawComments = <Map<String, String>>[];
    var title = 'YouTube Video ($videoId)';

    try {
      final pageResp = await http
          .get(
            Uri.parse('https://www.youtube.com/watch?v=$videoId'),
            headers: {
              'User-Agent': 'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36',
              'Accept-Language': 'en-US,en;q=0.9,tr;q=0.8',
            },
          )
          .timeout(const Duration(seconds: 12));

      if (pageResp.statusCode != 200) {
        throw HttpException('YouTube yanıt kodu: ${pageResp.statusCode}');
      }
      final body = pageResp.body;
      final titleMatch = RegExp(r'<title>(.*?)</title>', dotAll: true).firstMatch(body);
      if (titleMatch != null) {
        title = titleMatch.group(1)!.replaceAll(' - YouTube', '').trim();
      }
      if (body.contains('"commentsDisabled":true') || body.contains('Comments are turned off')) {
        throw const FormatException('Bu videoda yorumlar kapatılmış.');
      }

      final apiKey = RegExp(r'"INNERTUBE_API_KEY":"([^"]+)"').firstMatch(body)?.group(1);
      final clientVer = RegExp(r'"INNERTUBE_CLIENT_VERSION":"([^"]+)"').firstMatch(body)?.group(1) ?? '2.20241001.00.00';
      final initDataMatch = RegExp(r'var ytInitialData = (\{.*?\});</script>', dotAll: true).firstMatch(body);
      if (apiKey == null || initDataMatch == null) {
        throw const FormatException('Canlı yorum belirteci alınamadı; kayıtlı demo verilerini kullanabilirsiniz.');
      }

      final tokenMatch = RegExp(r'"continuationCommand":\{"token":"([^"]+)","request":"CONTINUATION_REQUEST_TYPE_WATCH_NEXT"\}')
          .firstMatch(initDataMatch.group(1)!);
      final commentToken = tokenMatch?.group(1) ??
          RegExp(r'"token":"(Eg0SC[^"]+)"').firstMatch(initDataMatch.group(1)!)?.group(1);
      if (commentToken == null) {
        throw const FormatException('Yorum bölümü kapalı veya erişilemiyor.');
      }

      final contResp = await http
          .post(
            Uri.parse('https://www.youtube.com/youtubei/v1/next?key=$apiKey'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'context': {
                'client': {'clientName': 'WEB', 'clientVersion': clientVer, 'hl': 'en', 'gl': 'US'}
              },
              'continuation': commentToken,
            }),
          )
          .timeout(const Duration(seconds: 12));

      if (contResp.statusCode == 200) {
        final contJson = contResp.body;
        // Extract modern entityPayload comment text entries robustly
        for (final m in RegExp(r'"content":\{"content":"((?:[^"\\]|\\.)*)"').allMatches(contJson)) {
          if (rawComments.length >= limit) break;
          final rawStr = m.group(1)!;
          final decoded = jsonDecode('"$rawStr"') as String;
          rawComments.add({'text': decoded, 'author': 'YouTube kullanıcısı', 'votes': ''});
        }
      }
    } on SocketException {
      throw const FormatException('İnternet bağlantısı yok. Uçak modunda kayıtlı analizleri açabilirsiniz.');
    } on TimeoutException {
      throw const FormatException('YouTube bağlantısı zaman aşımına uğradı.');
    }

    if (rawComments.isEmpty) {
      throw const FormatException('Canlı yorum çekilemedi (YouTube engel/sınır veya kapalı yorum). Kayıtlı demo analizlerini kullanın.');
    }
    return _scoreComments(title, videoId, rawComments, engine, fromCache: false);
  }

  Future<YouTubeAnalysisReport> loadAndAnalyzeCache(
    CachedDemoVideo demo,
    SentimentEngine engine,
  ) async {
    final raw = await rootBundle.loadString(demo.assetPath);
    final data = jsonDecode(raw) as Map<String, dynamic>;
    final list = (data['comments'] as List<dynamic>? ?? [])
        .map((e) => {
              'text': (e['text'] ?? '').toString(),
              'author': (e['author'] ?? '').toString(),
              'votes': (e['votes'] ?? '').toString(),
            })
        .toList();
    final title = (data['title'] ?? demo.label).toString();
    final videoId = (data['video_id'] ?? demo.slug).toString();
    return _scoreComments(title, videoId, list, engine, fromCache: true);
  }

  YouTubeAnalysisReport _scoreComments(
    String title,
    String videoId,
    List<Map<String, String>> rawList,
    SentimentEngine engine, {
    required bool fromCache,
  }) {
    final items = <YouTubeCommentItem>[];
    final langCounts = <String, int>{};
    final seen = <String>{};
    var spamCount = 0;
    var pos = 0, neg = 0, unc = 0;
    final aspectProbs = <String, List<double>>{
      for (final k in _aspectKeywords.keys) k: [],
    };

    for (final c in rawList) {
      final text = (c['text'] ?? '').trim();
      final norm = text.toLowerCase();
      if (_isSpam(text) || !seen.add(norm)) {
        spamCount++;
        continue;
      }
      final lang = TextPreprocessor.detectLanguage(text);
      final prob = engine.predictProb(text, lang: lang);
      final label = engine.labelFromProb(prob);
      if (label == 'Olumlu') {
        pos++;
      } else if (label == 'Olumsuz') {
        neg++;
      } else {
        unc++;
      }
      langCounts[lang] = (langCounts[lang] ?? 0) + 1;
      for (final entry in _aspectKeywords.entries) {
        if (entry.value.any((kw) => norm.contains(kw))) {
          aspectProbs[entry.key]!.add(prob);
        }
      }
      items.add(YouTubeCommentItem(
        text: text,
        author: c['author'] ?? '',
        votes: c['votes'] ?? '',
        lang: lang,
        posProb: prob,
        sentiment: label,
      ));
    }

    final total = items.isEmpty ? 1 : items.length;
    final posPct = pos / total * 100;
    final negPct = neg / total * 100;
    String overall;
    if (posPct > negPct + 10) {
      overall = 'Genel duygu olumlu';
    } else if (negPct > posPct + 10) {
      overall = 'Genel duygu olumsuz';
    } else {
      overall = 'Karışık / dengeli görüşler';
    }

    final karne = <AspectScore>[];
    for (final entry in aspectProbs.entries) {
      final ps = entry.value;
      if (ps.length < 3) {
        karne.add(AspectScore(aspect: entry.key, count: ps.length, posPct: null));
      } else {
        final pct = ps.where((p) => p >= engine.uncertainHigh).length / ps.length * 100;
        karne.add(AspectScore(aspect: entry.key, count: ps.length, posPct: pct));
      }
    }

    return YouTubeAnalysisReport(
      title: title,
      videoId: videoId,
      fromCache: fromCache,
      rawCount: rawList.length,
      spamCount: spamCount,
      comments: items,
      langCounts: langCounts,
      posCount: pos,
      negCount: neg,
      uncertainCount: unc,
      overallLabel: overall,
      filmKarnesi: karne,
    );
  }
}
