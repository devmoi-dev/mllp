import 'dart:async';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'ml_service.dart';

class LiveCameraPage extends StatefulWidget {
  const LiveCameraPage({super.key});

  @override
  State<LiveCameraPage> createState() => _LiveCameraPageState();
}

class _LiveCameraPageState extends State<LiveCameraPage> {
  CameraController? _controller;
  final MLService _mlService = MLService();
  List<PredictionResult>? _predictions;
  List<DetectionResult>? _detections;
  Timer? _throttleTimer;

  @override
  void initState() {
    super.initState();
    _initialize();
  }

  @override
  void dispose() {
    _throttleTimer?.cancel();
    _controller?.dispose();
    _mlService.dispose();
    super.dispose();
  }

  Future<void> _initialize() async {
    // Ensure model is loaded
    await _mlService.loadModel();

    // Get available cameras
    final cameras = await availableCameras();
    if (cameras.isEmpty) return;

    final camera = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );

    _controller = CameraController(
      camera,
      // Use a lower resolution to keep inference real-time on mobile devices.
      ResolutionPreset.low,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );

    await _controller!.initialize();

    if (!mounted) return;

    setState(() {});

    // Start image stream
  await _controller!.startImageStream(_processCameraImage);
  }

  void _processCameraImage(CameraImage image) {
    // Throttle to ~200ms between inferences
    if (_throttleTimer?.isActive ?? false) return;

    _throttleTimer = Timer(const Duration(milliseconds: 200), () {});

    // Convert YUV -> RGB bytes in background. CameraImage is not sendable
    // across isolates, so copy necessary data into a serializable Map.
    final Map<String, dynamic> isolatePayload = {
      'width': image.width,
      'height': image.height,
      'plane0': image.planes[0].bytes,
      'plane1': image.planes[1].bytes,
      'plane2': image.planes[2].bytes,
      'rowStride0': image.planes[0].bytesPerRow,
      'rowStride1': image.planes[1].bytesPerRow,
      'pixelStride1': image.planes[1].bytesPerPixel ?? 1,
    };
    // note: plane2 row/pixel stride not needed separately for current conversion

        compute(_convertYuv420ToImage, isolatePayload).then((rgbBytes) async {
      try {
        // The MLService currently expects a File for classifyImage; we'll add classifyBytes method.
        if (_mlService.isModelLoaded) {
              if (_mlService.isDetectionModel) {
                final dets = await _mlService.detectImageBytes(rgbBytes, image.width, image.height, scoreThreshold: 0.5);
                debugPrint('LiveCamera: detections=${dets.length}');
                if (!mounted) return;
                setState(() {
                  _detections = dets;
                });
              } else {
                // Fallback to classification for non-detection models
                final preds = await _mlService.classifyImageBytes(rgbBytes, image.width, image.height);
                debugPrint('LiveCamera: top prediction=${preds.isNotEmpty ? preds.first.toString() : 'none'}');
                if (!mounted) return;
                setState(() {
                  _predictions = preds;
                  _detections = null;
                });
              }
        }
      } catch (e) {
        debugPrint('Live inference error: $e');
      }
    });
  }

  static Uint8List _convertYuv420ToImage(Map<String, dynamic> params) {
    final int width = params['width'] as int;
    final int height = params['height'] as int;

    final Uint8List plane0 = params['plane0'] as Uint8List;
    final Uint8List plane1 = params['plane1'] as Uint8List;
    final Uint8List plane2 = params['plane2'] as Uint8List;

    final int rowStride0 = params['rowStride0'] as int;
    final int rowStride1 = params['rowStride1'] as int;
    final int pixelStride1 = params['pixelStride1'] as int;

    final imageBytes = Uint8List(width * height * 3);
    int index = 0;

    for (int y = 0; y < height; y++) {
      final int uvRow = (y / 2).floor();
      for (int x = 0; x < width; x++) {
        final int uvCol = (x / 2).floor();

        final int yIndex = y * rowStride0 + x;
        final int uvIndex = uvRow * rowStride1 + uvCol * pixelStride1;

        final int yVal = plane0[yIndex];
        final int uVal = plane1[uvIndex];
        final int vVal = plane2[uvIndex];

        int r = (yVal + (1.370705 * (vVal - 128))).round();
        int g = (yVal - (0.337633 * (uVal - 128)) - (0.698001 * (vVal - 128))).round();
        int b = (yVal + (1.732446 * (uVal - 128))).round();

        r = r.clamp(0, 255);
        g = g.clamp(0, 255);
        b = b.clamp(0, 255);

        imageBytes[index++] = r;
        imageBytes[index++] = g;
        imageBytes[index++] = b;
      }
    }

    return imageBytes;
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Live Camera Inference'),
      ),
      body: _controller == null || !_controller!.value.isInitialized
          ? const Center(child: CircularProgressIndicator())
          : Column(
              children: [
                AspectRatio(
                  aspectRatio: _controller!.value.aspectRatio,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      CameraPreview(_controller!),
                      if (_detections != null && _detections!.isNotEmpty)
                        CustomPaint(
                          painter: _DetectionPainter(_detections!, _controller!.value.previewSize!),
                        ),
                      if ((_detections == null || _detections!.isEmpty) && _predictions != null && _predictions!.isNotEmpty)
                        Positioned(
                          left: 12,
                          top: 12,
                          child: Container(
                            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
                            decoration: BoxDecoration(color: Colors.black54, borderRadius: BorderRadius.circular(6)),
                            child: Text(
                              '${_predictions!.first.label} ${_predictions!.first.confidence.toStringAsFixed(1)}%',
                              style: const TextStyle(color: Colors.white, fontSize: 14),
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
                const SizedBox(height: 8),
                if (_predictions != null)
                  Expanded(
                    child: ListView(
                      padding: const EdgeInsets.all(12),
                      children: _predictions!
                          .map((p) => ListTile(
                                title: Text(p.label),
                                trailing: Text('${p.confidence.toStringAsFixed(1)}%'),
                              ))
                          .toList(),
                    ),
                  ),
              ],
            ),
    );
  }
}

class _DetectionPainter extends CustomPainter {
  final List<dynamic> detections;
  final Size previewSize; // dimensions reported by CameraController.previewSize

  _DetectionPainter(this.detections, this.previewSize);

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.0
      ..color = Colors.red;

    final textPainter = TextPainter(textDirection: TextDirection.ltr);

    // Calculate scale/offset to map normalized model coordinates to widget size
    final double previewAspect = previewSize.width / previewSize.height;
    final double widgetAspect = size.width / size.height;

    double scaleX = 1.0, scaleY = 1.0, offsetX = 0.0, offsetY = 0.0;
    if (widgetAspect > previewAspect) {
      // widget is wider -> letterbox horizontally
      scaleY = size.height / previewSize.height;
      scaleX = scaleY;
      final fittedWidth = previewSize.width * scaleX;
      offsetX = (size.width - fittedWidth) / 2.0;
    } else {
      // widget taller -> letterbox vertically
      scaleX = size.width / previewSize.width;
      scaleY = scaleX;
      final fittedHeight = previewSize.height * scaleY;
      offsetY = (size.height - fittedHeight) / 2.0;
    }

    for (final d in detections) {
      String label = 'obj';
      double conf = 0.0;
      double left = 0.0, top = 0.0, right = 0.0, bottom = 0.0;

      if (d is DetectionResult) {
        label = d.label;
        conf = d.confidence;
        left = d.left;
        top = d.top;
        right = d.right;
        bottom = d.bottom;
      } else if (d is Map) {
        label = (d['label'] ?? d['class'] ?? d['name'] ?? 'obj').toString();
        conf = ((d['confidence'] ?? d['score'] ?? d['probability']) as num?)?.toDouble() ?? 0.0;
        left = ((d['left'] ?? d['xmin']) as num?)?.toDouble() ?? 0.0;
        top = ((d['top'] ?? d['ymin']) as num?)?.toDouble() ?? 0.0;
        right = ((d['right'] ?? d['xmax']) as num?)?.toDouble() ?? 0.0;
        bottom = ((d['bottom'] ?? d['ymax']) as num?)?.toDouble() ?? 0.0;
      } else {
        // Fallback with dynamic access (safe tries)
        try {
          final dynamic ld = d;
          label = (ld.label ?? ld['label'] ?? 'obj').toString();
          conf = ((ld.confidence ?? ld['confidence'] ?? 0) as num).toDouble();
          left = ((ld.left ?? ld['left'] ?? 0) as num).toDouble();
          top = ((ld.top ?? ld['top'] ?? 0) as num).toDouble();
          right = ((ld.right ?? ld['right'] ?? 0) as num).toDouble();
          bottom = ((ld.bottom ?? ld['bottom'] ?? 0) as num).toDouble();
        } catch (_) {
          continue; // can't parse this detection
        }
      }

      // Map normalized coords to canvas
      final rect = Rect.fromLTRB(
        offsetX + left * previewSize.width * scaleX,
        offsetY + top * previewSize.height * scaleY,
        offsetX + right * previewSize.width * scaleX,
        offsetY + bottom * previewSize.height * scaleY,
      );

      // Draw bounding box
      canvas.drawRect(rect, paint);

      // Prepare label text and ensure it fits on screen
      final labelText = '$label ${conf.toStringAsFixed(1)}%';
      final tp = TextSpan(
        text: labelText,
        style: const TextStyle(color: Colors.yellow, fontSize: 12),
      );
      textPainter.text = tp;
      textPainter.layout();

      double tx = rect.left;
      double ty = rect.top - textPainter.height;
      if (ty < 0) ty = rect.top + 2.0; // place below box if above would be off-screen
      if (tx < 0) tx = 0.0;
      if (tx + textPainter.width > size.width) tx = size.width - textPainter.width;

      // Draw background for label for readability
      final bgPaint = Paint()..color = Colors.black.withOpacity(0.6);
      final bgRect = Rect.fromLTWH(tx - 2.0, ty - 2.0, textPainter.width + 4.0, textPainter.height + 4.0);
      canvas.drawRect(bgRect, bgPaint);

      // Paint text
      textPainter.paint(canvas, Offset(tx, ty));
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
