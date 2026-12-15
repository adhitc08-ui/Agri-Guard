import 'dart:convert';
import 'dart:math';

import 'package:flutter/services.dart';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as im;
import 'package:shared_preferences/shared_preferences.dart';
import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

import 'analysis_result.dart';
import 'native.dart' if (dart.library.js_interop) 'browser.dart';

class AnalysisException implements Exception {
  final String message;
  const AnalysisException(this.message);
  @override
  String toString() => message;
}

// Separable triangular filter with Pillow pixel centers and antialias support.
List<List<(int, double)>> taps(int n, int out, int offset) {
  final scale = n / out, r = max(1.0, scale);
  return List.generate(224, (i) {
    final mid = (i + offset + .5) * scale - .5;
    final weights = [
      for (
        int j = max(0, (mid - r).ceil());
        j <= min(n - 1, (mid + r).floor());
        j++
      )
        (j, 1 - (mid - j).abs() / r),
    ];
    final sum = weights.fold<double>(0, (v, t) => v + t.$2);
    return [for (final t in weights) (t.$1, t.$2 / sum)];
  });
}

(int, int) dims(int w, int h, bool disease) =>
    disease ? ((256 * w) ~/ min(w, h), (256 * h) ~/ min(w, h)) : (224, 224);
int center(int n) {
  final d = n - 224;
  return d ~/ 2 + (d % 4 == 3 ? 1 : 0);
}

(Float32List, bool) prepare((Uint8List, bool) args) {
  final bytes = args.$1;
  final decoder = im.findDecoderForData(bytes);
  if (decoder is! im.JpegDecoder &&
      decoder is! im.PngDecoder &&
      decoder is! im.WebPDecoder) {
    throw const FormatException();
  }
  final info = decoder!.startDecode(bytes)!;
  if (info.width * info.height > 20000000 ||
      max(info.width, info.height) > 8192 ||
      min(info.width, info.height) < 32 ||
      max(info.width, info.height) > 10 * min(info.width, info.height)) {
    throw const FormatException();
  }
  final image = im
      .bakeOrientation(decoder.decodeFrame(0)!)
      .convert(format: im.Format.uint8);
  final w = image.width, h = image.height;
  final (dw, dh) = dims(w, h, args.$2);
  final xs = taps(w, dw, center(dw)), ys = taps(h, dh, center(dh));
  final buf = Uint8List(h * 224 * 3),
      rgb = image.getBytes(order: im.ChannelOrder.rgb);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < 224; x++) {
      for (int c = 0; c < 3; c++) {
        double v = 0;
        for (final t in xs[x]) {
          v += rgb[(y * w + t.$1) * 3 + c] * t.$2;
        }
        buf[(y * 224 + x) * 3 + c] = v.round();
      }
    }
  }
  final input = Float32List(3 * 50176);
  bool flat = true;
  for (int c = 0; c < 3; c++) {
    double sum = 0, squares = 0;
    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        double v = 0;
        for (final t in ys[y]) {
          v += buf[(t.$1 * 224 + x) * 3 + c] * t.$2;
        }
        final b = v.round();
        sum += b;
        squares += b * b;
        input[c * 50176 + y * 224 + x] =
            (b / 255 - [.485, .456, .406][c]) / [.229, .224, .225][c];
      }
    }
    if (squares / 50176 - pow(sum / 50176, 2) >= 25) {
      flat = false;
    }
  }
  return (input, flat || image.hasAlpha);
}

class AnalysisService {
  static final db = SharedPreferencesAsync();
  static const url = String.fromEnvironment('SUPABASE_URL'),
      key = String.fromEnvironment('SUPABASE_PUBLISHABLE_KEY');
  static bool busy = false;
  static String newRequest() {
    final rng = Random.secure();
    return List.generate(
      16,
      (_) => rng.nextInt(256).toRadixString(16).padLeft(2, '0'),
    ).join();
  }

  static Future<dynamic> read(String k, dynamic fallback) async =>
      jsonDecode(await db.getString(k) ?? jsonEncode(fallback));
  static Future<void> write(String k, dynamic v) =>
      db.setString(k, jsonEncode(v));
  static Future<dynamic> rpc(String fn, Map body) async {
    if (!url.startsWith('https://') || !key.startsWith('sb_publishable_')) {
      throw const AnalysisException('Regional service is not configured.');
    }
    Future<http.Response> post(String path, Map data, [String? token]) => http
        .post(
          Uri.parse('$url/$path'),
          headers: {
            'apikey': key,
            'Content-Type': 'application/json',
            if (token != null) 'Authorization': 'Bearer $token',
          },
          body: jsonEncode(data),
        )
        .timeout(const Duration(seconds: 12));
    Map auth = await read('session', {});
    if (auth.isEmpty ||
        (auth['expires_at'] ?? 0) <
            DateTime.now().millisecondsSinceEpoch ~/ 1000 + 90) {
      final res = auth.isEmpty
          ? await post('auth/v1/signup', {})
          : await post('auth/v1/token?grant_type=refresh_token', {
              'refresh_token': auth['refresh_token'],
            });
      if (res.statusCode != 200) {
        throw const AnalysisException('Regional sign-in failed.');
      }
      auth = jsonDecode(res.body);
      await write('session', auth);
    }
    final res = await post('rest/v1/rpc/$fn', body, auth['access_token']);
    if (res.statusCode >= 300) {
      throw const AnalysisException('Regional sync failed.');
    }
    return res.body.isEmpty ? null : jsonDecode(res.body);
  }

  static Future<Map<String, dynamic>> community(
    String path, {
    Map<String, dynamic>? profile,
  }) async {
    Map<String, dynamic> p = await read('profile', {
      'nickname': '',
      'area': '',
      'sharing': false,
    });
    if (profile != null) {
      if (profile['sharing'] && url.isEmpty) {
        throw const AnalysisException(
          'Sharing is unavailable until configured.',
        );
      }
      if (p['sharing'] &&
          (p['area'] != profile['area'] || !profile['sharing'])) {
        await write('withdraw', true);
      }
      await write('profile', profile);
      p = profile;
    }
    if (await read('withdraw', false)) {
      try {
        await rpc('forget_reports', {});
        await write('withdraw', false);
      } catch (_) {
        if (profile != null) {
          throw const AnalysisException(
            'Sharing paused locally. Reconnect and save again to remove regional data.',
          );
        }
      }
    }
    if (path == 'alerts' && url.isNotEmpty) {
      final List pending = await read('pendingDeletes', []);
      for (final id in pending) {
        await rpc('remove_report', {'rid': id});
      }
      if (pending.isNotEmpty) {
        await write('pendingDeletes', []);
      }
    }
    if (path == 'profile') return p;
    if (p['area'] == '') return {'area': '', 'alerts': []};
    return await rpc('regional_feed', {'region': p['area']});
  }

  static Future<dynamic> reports(
    String path, {
    bool delete = false,
    Map<String, String>? filters,
  }) async {
    List rows = await read('history', []);
    if (path.startsWith('/') && path != '/summary') {
      final row = rows.firstWhere((r) => r['id'] == path.substring(1));
      if (delete) {
        if (row['shared'] == true) {
          final List pending = await read('pendingDeletes', []);
          await write('pendingDeletes', [...pending, row['id']]);
        }
        rows.remove(row);
        await write('history', rows);
      }
      return row;
    }
    rows = rows
        .where(
          (r) =>
              filters == null ||
              filters.entries.every((e) => r[e.key] == e.value),
        )
        .toList();
    if (path == '/summary') {
      return {
        'total': rows.length,
        for (final m in ScanMode.values)
          m.name: rows.where((r) => r['mode'] == m.name).length,
        'healthy': rows.where((r) => r['health'] == 'Appears healthy').length,
        'uncertain': rows.where((r) => r['status'] == 'uncertain').length,
      };
    }
    return rows;
  }

  static Future<AnalysisResult> analyzeCrop({
    required XFile image,
    required String crop,
    required ScanMode mode,
    String? requestId,
  }) async {
    if (busy || !mode.crops.contains(crop)) {
      throw const AnalysisException(
        'Check the crop or wait for the current scan.',
      );
    }
    busy = true;
    try {
      final bytes = await image.readAsBytes();
      if (bytes.length > 8388608) {
        throw const AnalysisException('Use a photo under 8 MB.');
      }
      final (x, poor) = await compute(prepare, (
        bytes,
        mode == ScanMode.disease,
      ));
      final labels = List<String>.from(
        jsonDecode(
          await rootBundle.loadString('models/${mode.name}.json'),
        )['labels'],
      );
      final logits = await runModel(mode.name, x);
      if (logits.length != labels.length || !logits.every((v) => v.isFinite)) {
        throw const FormatException();
      }
      final top = logits.reduce(max);
      final probs = logits.map((v) => exp(v - top)).toList();
      final sum = probs.reduce((a, b) => a + b);
      final selected = List.generate(labels.length, (i) => i)
          .where((i) => labels[i].startsWith('$crop - '))
          .reduce((a, b) => probs[a] >= probs[b] ? a : b);
      final label = labels[selected].split(' - ').last,
          score = probs[selected] / sum;
      final conflict = selected != logits.indexOf(top);
      final uncertain = poor || conflict || score < .55;
      final advice = [
        if (conflict) 'The strongest match belongs to another crop.',
        if (uncertain)
          'Check crop and mode. Retake a clear close-up in daylight.'
        else if (mode == ScanMode.pest)
          'Inspect nearby plants and photograph the insect from another angle.'
        else if (label == 'Healthy')
          'Keep monitoring the plant for new symptoms.'
        else
          'Check nearby leaves and document any spread.',
        'Confirm with a local agricultural expert before treatment.',
      ];
      final row = {
        'id': requestId ?? newRequest(),
        'created': DateTime.now().toUtc().toIso8601String(),
        'mode': mode.name,
        'crop': crop,
        'label': label,
        'status': uncertain ? 'uncertain' : 'ok',
        'confidence': score,
        'global_prediction': labels[logits.indexOf(top)],
        'global_confidence': 1 / sum,
        'health': mode == ScanMode.pest
            ? null
            : uncertain
            ? 'Uncertain'
            : label == 'Healthy'
            ? 'Appears healthy'
            : 'Possible disease',
        'advice': advice,
      };
      try {
        final List rows = await read('history', []);
        if (!rows.any((r) => r['id'] == row['id'])) {
          final p = await read('profile', {});
          final share =
              p['sharing'] == true &&
              !uncertain &&
              label != 'Healthy' &&
              !await read('withdraw', false);
          row['shared'] = share;
          rows.insert(0, row);
          await write('history', rows);
          if (share) {
            try {
              await rpc('submit_report', {
                'rid': row['id'],
                'region': p['area'],
                'kind': mode.name,
                'plant': crop,
                'finding': label,
                'digest': sha256.convert(bytes).toString(),
              });
            } catch (_) {
              advice.add('Regional sharing could not be confirmed.');
            }
          }
        }
      } catch (_) {
        advice.add('History storage unavailable. Save a copy of this result.');
      }
      return AnalysisResult.fromJson({
        ...row,
        'disease': label,
        'is_mock': false,
        'symptoms': [],
        'disclaimer': 'Model scores cannot confirm a diagnosis. Unrelated images may be misclassified.',
      });
    } on AnalysisException {
      rethrow;
    } catch (_) {
      throw const AnalysisException(
        'Scan failed. Use JPEG, PNG or WebP, check offline files and free memory, then retry.',
      );
    } finally {
      busy = false;
    }
  }
}
