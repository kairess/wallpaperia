// livephoto: 정지 사진 + 영상 -> iPhone 잠금화면에서 움직이는 Live Photo 한 쌍 (HEIC + MOV).
//
//   livephoto <still image> <movie> <output dir> <name> [still seconds = 1.5]
//
// Photos가 둘을 한 장으로 묶는 조건: HEIC의 MakerApple "17"과 MOV의 content.identifier가 같은 UUID,
// 그리고 정지 사진의 시점을 표시하는 still-image-time 샘플.
// 잠금화면 배경화면이 'Motion Not Available' 없이 움직이는 조건 (애플 비공개, 실기기 측정값):
//   - HEVC Main 8-bit, 프레임 재정렬 없음, 1초마다 키 프레임, Rec.709, 긴 변 1920px 이하 (입력 영상 크기를 그대로 씀)
//   - 프레임마다 live-photo-info 샘플 (카메라 기록 1개)
//   - still-image-time(-1) + still-image-transform(단위행렬)을 600 타임스케일의 한 샘플로
//   - 두 메타데이터 트랙 모두 영상 트랙을 cdsc로 참조
//   - 정지 사진 시점은 0.5초 이후
// 형식과 카메라 기준값은 LivePaper의 실기기 측정 (MIT, 아래 고지)이며 Glitter Live, open-wallpaper-engine-mac도
// 같은 값을 쓴다.

import AVFoundation
import CoreMedia
import Foundation
import ImageIO
import UniformTypeIdentifiers
import VideoToolbox

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

extension Data {
    init(hex: String) {
        var bytes: [UInt8] = []
        var i = hex.startIndex
        while i < hex.endIndex {
            let j = hex.index(i, offsetBy: 2)
            bytes.append(UInt8(hex[i..<j], radix: 16)!)
            i = j
        }
        self.init(bytes)
    }

    mutating func appendBE<T: FixedWidthInteger>(_ value: T) {
        Swift.withUnsafeBytes(of: value.bigEndian) { append(contentsOf: $0) }
    }
}

/// QuickTime atom: [size][fourCC][payload]
func atom(_ fourCC: String, _ payload: Data) -> Data {
    var d = Data()
    d.appendBE(UInt32(8 + payload.count))
    d.append(Data(fourCC.utf8))
    d.append(payload)
    return d
}

/// 키 테이블과 메타데이터 샘플은 fourCC 자리에 로컬 키 ID를 쓴다.
func atom(key: UInt32, _ payload: Data) -> Data {
    var d = Data()
    d.appendBE(UInt32(8 + payload.count))
    d.appendBE(key)
    d.append(payload)
    return d
}

enum Meta {
    static let contentIdentifierKey = "com.apple.quicktime.content.identifier"
    static let stillImageTimeKey = "com.apple.quicktime.still-image-time"
    static let stillTransformKey = "com.apple.quicktime.live-photo-still-image-transform"
    static let infoKey = "com.apple.quicktime.live-photo-info"
    static let infoDataType = "com.apple.quicktime.com.apple.quicktime.live-photo-info"  // 카메라가 쓰는 그대로 (접두사 중복)
    static let timescale: CMTimeScale = 600

    // 카메라 기준값 (LivePaper 측정): live-photo-info 설정의 캡처 크기, 버전 plist, 프레임당 기록
    static let cameraDims = (width: UInt32(1920), height: UInt32(1440))
    static let cameraSetupPlist = Data(hex:
        "62706c6973743030d301020304050c5f10214c69766550686f746f4d65746164"
        + "61746153657475704461746156657273696f6e5d53797374656d56657273696f"
        + "6e5f10114672616d65776f726b56657273696f6e731001d3060708090a0b5f10"
        + "1350726f647563744275696c6456657273696f6e5b50726f647563744e616d65"
        + "5e50726f6475637456657273696f6e583231413532373768596950686f6e6520"
        + "4f535431372e30d40d0e0f10111213145a436f72654d6f74696f6e5d434d4361"
        + "7074757265436f72655e483130495350536572766963657359436f72654d6564"
        + "696158323836382e302e32573434362e352e335432302e325e333034352e3639"
        + "2e322e31312e340008000f0033004100550057005e00740080008f009800a200"
        + "a700b000bb00c900d800e200eb00f300f8000000000000020100000000000000"
        + "1500000000000000000000000000000107")
    static let cameraInfoPayload = Data(hex:
        "03000000bdc36d3ce3b5eb6d800000007b80ad425a2d64410a08cb3e7feea6bd"
        + "79e9f63f000080400400ff000000000000000000000000000000000000000000"
        + "07000000525e873ee66e52bf1b2a6ac4d37862bf761ed23dde3f8ec313f52f39"
        + "b2f04439ff309dbf1a17f1ed1b070000206796ed1b0700000000000000000000"
        + "0000000000000000")

    static func keyd(_ key: String) -> Data { atom("keyd", Data("mdta".utf8) + Data(key.utf8)) }

    static func wellKnown(_ type: UInt32) -> Data {
        var d = Data()
        d.appendBE(UInt32(0))
        d.appendBE(type)
        return d
    }

    static func reverseDNS(_ type: String) -> Data {
        var d = Data()
        d.appendBE(UInt32(1))
        d.append(Data(type.utf8))
        return d
    }

    /// mebx 샘플 설명: 예약 6바이트, 데이터 참조 인덱스 1, 키 테이블
    static func format(keys: Data) throws -> CMFormatDescription {
        var body = Data(count: 6)
        body.appendBE(UInt16(1))
        body.append(atom("keys", keys))
        let data = atom("mebx", body)
        var description: CMFormatDescription?
        let status = data.withUnsafeBytes { buffer in
            CMMetadataFormatDescriptionCreateFromBigEndianMetadataDescriptionData(
                allocator: kCFAllocatorDefault, bigEndianMetadataDescriptionData: buffer.bindMemory(to: UInt8.self).baseAddress!,
                size: data.count, flavor: nil, formatDescriptionOut: &description)
        }
        guard status == noErr, let description else { throw Failure("metadata format \(status)") }
        return description
    }

    static func infoFormat() throws -> CMFormatDescription {
        var dims = Data()
        dims.appendBE(cameraDims.width)
        dims.appendBE(cameraDims.height)
        let setup = atom("cfgv", cameraSetupPlist) + atom("dims", dims)
        let key = keyd(infoKey) + atom("dtyp", reverseDNS(infoDataType)) + atom("setu", setup)
            + atom("ctps", atom("dtyp", wellKnown(0)))  // raw data
        return try format(keys: atom(key: 1, key))
    }

    static func stillFormat() throws -> CMFormatDescription {
        let time = keyd(stillImageTimeKey) + atom("dtyp", wellKnown(0x41))        // int8
        let transform = keyd(stillTransformKey) + atom("dtyp", wellKnown(0x53))   // 3x3 float64
        return try format(keys: atom(key: 1, time) + atom(key: 2, transform))
    }

    static func sample(_ bytes: Data, format: CMFormatDescription, at time: CMTime, duration: CMTime) throws -> CMSampleBuffer {
        var block: CMBlockBuffer?
        var status = CMBlockBufferCreateWithMemoryBlock(
            allocator: kCFAllocatorDefault, memoryBlock: nil, blockLength: bytes.count, blockAllocator: kCFAllocatorDefault,
            customBlockSource: nil, offsetToData: 0, dataLength: bytes.count, flags: kCMBlockBufferAssureMemoryNowFlag,
            blockBufferOut: &block)
        guard status == noErr, let block else { throw Failure("block buffer \(status)") }
        status = bytes.withUnsafeBytes {
            CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block, offsetIntoDestination: 0, dataLength: bytes.count)
        }
        guard status == noErr else { throw Failure("block bytes \(status)") }
        var timing = CMSampleTimingInfo(duration: duration, presentationTimeStamp: time, decodeTimeStamp: .invalid)
        var size = bytes.count
        var sample: CMSampleBuffer?
        status = CMSampleBufferCreateReady(
            allocator: kCFAllocatorDefault, dataBuffer: block, formatDescription: format, sampleCount: 1,
            sampleTimingEntryCount: 1, sampleTimingArray: &timing, sampleSizeEntryCount: 1, sampleSizeArray: &size,
            sampleBufferOut: &sample)
        guard status == noErr, let sample else { throw Failure("sample \(status)") }
        return sample
    }

    static func stillSample(format: CMFormatDescription, at time: CMTime) throws -> CMSampleBuffer {
        var identity = Data()
        for v in [1.0, 0, 0, 0, 1, 0, 0, 0, 1] { identity.appendBE(v.bitPattern) }
        let payload = atom(key: 1, Data([UInt8(bitPattern: -1)])) + atom(key: 2, identity)
        return try sample(payload, format: format, at: time, duration: CMTime(value: 1, timescale: timescale))
    }

    static func infoSample(format: CMFormatDescription, at time: CMTime, duration: CMTime) throws -> CMSampleBuffer {
        try sample(atom(key: 1, cameraInfoPayload), format: format, at: time, duration: duration)
    }
}

func frameTime(_ index: Int, fps: Int) -> CMTime {
    CMTimeConvertScale(CMTime(value: CMTimeValue(index), timescale: CMTimeScale(fps)), timescale: Meta.timescale,
                       method: .roundHalfAwayFromZero)
}

func waitReady(_ input: AVAssetWriterInput, _ writer: AVAssetWriter) throws {
    while !input.isReadyForMoreMediaData {
        if writer.status == .failed { throw Failure("writer failed: \(writer.error?.localizedDescription ?? "?")") }
        usleep(1000)
    }
}

// MARK: main

let args = CommandLine.arguments
guard args.count >= 5 else {
    FileHandle.standardError.write("usage: livephoto <still image> <movie> <output dir> <name> [still seconds = 1.5]\n".data(using: .utf8)!)
    exit(2)
}
let stillURL = URL(fileURLWithPath: args[1]), movieURL = URL(fileURLWithPath: args[2])
let outDir = URL(fileURLWithPath: args[3], isDirectory: true)
let name = args[4]
let stillSeconds = args.count > 5 ? Double(args[5]) ?? 1.5 : 1.5
let identifier = UUID().uuidString
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
let heicURL = outDir.appendingPathComponent("\(name).HEIC"), movURL = outDir.appendingPathComponent("\(name).MOV")
for url in [heicURL, movURL] { try? FileManager.default.removeItem(at: url) }

// 1) 정지 사진 -> HEIC (MakerApple "17" = 식별자)
guard let stillSource = CGImageSourceCreateWithURL(stillURL as CFURL, nil),
      let still = CGImageSourceCreateImageAtIndex(stillSource, 0, nil),
      let destination = CGImageDestinationCreateWithURL(heicURL as CFURL, UTType.heic.identifier as CFString, 1, nil) else {
    throw Failure("cannot read still or create HEIC")
}
CGImageDestinationAddImage(destination, still, [
    kCGImagePropertyMakerAppleDictionary: ["17": identifier],
    kCGImageDestinationLossyCompressionQuality: 0.95,
] as CFDictionary)
guard CGImageDestinationFinalize(destination) else { throw Failure("HEIC write failed") }

// 2) 영상 -> 잠금화면용 MOV
let asset = AVURLAsset(url: movieURL)
guard let videoTrack = try await asset.loadTracks(withMediaType: .video).first else { throw Failure("no video track") }
let size = try await videoTrack.load(.naturalSize)
let fps = Int(try await videoTrack.load(.nominalFrameRate).rounded())
let width = Int(size.width), height = Int(size.height)
guard max(width, height) <= 1920, width % 2 == 0, height % 2 == 0 else {
    throw Failure("movie must be at most 1920 px on its long side with even sides, got \(width)x\(height)")
}

let reader = try AVAssetReader(asset: asset)
let readerOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
])
readerOutput.alwaysCopiesSampleData = false
reader.add(readerOutput)

let writer = try AVAssetWriter(outputURL: movURL, fileType: .mov)
let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: AVVideoCodecType.hevc,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoColorPropertiesKey: [
        AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
        AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
    ],
    AVVideoCompressionPropertiesKey: [
        AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main_AutoLevel as String,
        AVVideoAllowFrameReorderingKey: false,
        AVVideoMaxKeyFrameIntervalKey: fps,
        AVVideoExpectedSourceFrameRateKey: fps,
        AVVideoAverageBitRateKey: 12_000_000,
    ],
])
videoInput.expectsMediaDataInRealTime = false
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: videoInput, sourcePixelBufferAttributes: nil)
writer.add(videoInput)

let contentID = AVMutableMetadataItem()
contentID.keySpace = .quickTimeMetadata
contentID.key = Meta.contentIdentifierKey as NSString
contentID.value = identifier as NSString
contentID.dataType = kCMMetadataBaseDataType_UTF8 as String
writer.metadata = [contentID]

let infoFormat = try Meta.infoFormat(), stillFormat = try Meta.stillFormat()
let infoInput = AVAssetWriterInput(mediaType: .metadata, outputSettings: nil, sourceFormatHint: infoFormat)
let stillInput = AVAssetWriterInput(mediaType: .metadata, outputSettings: nil, sourceFormatHint: stillFormat)
let referent = AVAssetTrack.AssociationType.metadataReferent.rawValue
for input in [infoInput, stillInput] {
    input.expectsMediaDataInRealTime = false
    guard writer.canAdd(input) else { throw Failure("cannot add metadata input") }
    writer.add(input)
    guard input.canAddTrackAssociation(withTrackOf: videoInput, type: referent) else { throw Failure("no cdsc association") }
    input.addTrackAssociation(withTrackOf: videoInput, type: referent)
}

guard writer.startWriting() else { throw Failure("startWriting: \(writer.error?.localizedDescription ?? "?")") }
writer.startSession(atSourceTime: .zero)
guard reader.startReading() else { throw Failure("startReading: \(reader.error?.localizedDescription ?? "?")") }

let duration = try await asset.load(.duration)
let frameCount = max(1, Int((duration.seconds * Double(fps)).rounded()))
let earliest = Int((0.5 * Double(fps)).rounded(.up))
let keyFrame = min(max(Int((stillSeconds * Double(fps)).rounded()), earliest), frameCount - 1)

// 정지 사진 시점은 미리 알기 때문에 먼저 쓰고 트랙을 닫는다 (그래야 기록기가 이 트랙을 기다리며 멈추지 않는다)
try waitReady(stillInput, writer)
guard stillInput.append(try Meta.stillSample(format: stillFormat, at: frameTime(keyFrame, fps: fps))) else {
    throw Failure("still sample append failed")
}
stillInput.markAsFinished()

let frameDuration = frameTime(1, fps: fps)
var index = 0
while let sampleBuffer = readerOutput.copyNextSampleBuffer() {
    guard let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { continue }
    let t = frameTime(index, fps: fps)
    try waitReady(videoInput, writer)
    guard adaptor.append(pixels, withPresentationTime: t) else { throw Failure("frame \(index) append failed") }
    try waitReady(infoInput, writer)
    guard infoInput.append(try Meta.infoSample(format: infoFormat, at: t, duration: frameDuration)) else {
        throw Failure("info \(index) append failed")
    }
    index += 1
}
videoInput.markAsFinished()
infoInput.markAsFinished()
writer.endSession(atSourceTime: frameTime(index, fps: fps))
await writer.finishWriting()
guard writer.status == .completed else { throw Failure("finish: \(writer.error?.localizedDescription ?? "?")") }

let result: [String: Any] = [
    "identifier": identifier, "heic": heicURL.path, "mov": movURL.path, "frames": index, "fps": fps,
    "key_frame": keyFrame, "key_seconds": Double(keyFrame) / Double(fps), "movie_size": [width, height],
    "still_size": [still.width, still.height],
]
print(String(data: try JSONSerialization.data(withJSONObject: result), encoding: .utf8)!)

// LivePaper's notice, for the metadata layout and camera reference values above:
//
// MIT License
//
// Copyright (c) 2026 Yuyang Zeng
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
