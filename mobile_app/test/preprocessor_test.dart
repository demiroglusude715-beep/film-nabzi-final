import 'package:flutter_test/flutter_test.dart';
import 'package:film_nabzi/services/text_preprocessor.dart';
import 'package:film_nabzi/services/youtube_service.dart';

void main() {
  group('TextPreprocessor TR/EN parity', () {
    test('Turkish uppercase I and dotted İ fold properly', () {
      expect(TextPreprocessor.cleanText('IŞIK harika <br /> 👍', lang: 'tr'),
          'ışık harika emoji_thumbs_up');
      expect(TextPreprocessor.cleanText('İYİ film değildi!', lang: 'tr'),
          'iyi film değildi !');
    });

    test('English uppercase I and IMDB stay ASCII', () {
      expect(TextPreprocessor.cleanText('I watched this on IMDB :)', lang: 'en'),
          'i watched this on imdb emoji_smile');
    });

    test('Emoji reversal stays identical lowercase ASCII across languages', () {
      expect(TextPreprocessor.cleanText('Harika film 🤮', lang: 'tr'),
          'harika film emoji_vomit');
      expect(TextPreprocessor.cleanText('Amazing masterpiece 🤮', lang: 'en'),
          'amazing masterpiece emoji_vomit');
    });

    test('Encoding pads post and truncates post accurately', () {
      final vocab = {'<pad>': 0, '<oov>': 1, 'iyi': 2, 'film': 3};
      final ids = TextPreprocessor.encodeTokens(['iyi', 'bilinmeyen', 'film'], vocab, maxLen: 5);
      expect(ids, [2, 1, 3, 0, 0]);
    });
  });

  group('YouTubeService URL parser', () {
    test('Parses watch, youtu.be, shorts URLs', () {
      expect(YouTubeService.extractVideoId('https://www.youtube.com/watch?v=YoHD9XEInc0'),
          'YoHD9XEInc0');
      expect(YouTubeService.extractVideoId('https://youtu.be/zSWdZVtXT7E?t=15'),
          'zSWdZVtXT7E');
      expect(YouTubeService.extractVideoId('https://www.youtube.com/shorts/2arSkSq2W1U'),
          '2arSkSq2W1U');
      expect(() => YouTubeService.extractVideoId('https://example.com/nope'),
          throwsFormatException);
    });
  });
}
