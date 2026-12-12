// checklive: Live Photo 한 쌍이 잠금화면 조건을 갖췄는지 확인한다.
//
//   checklive <still.HEIC> <movie.MOV>

import AVFoundation
import Foundation
import ImageIO

let args = CommandLine.arguments
guard args.count == 3 else { print("usage: checklive <still.HEIC> <movie.MOV>"); exit(2) }

var stillID: String?
if let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[1]) as CFURL, nil),
   let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
   let maker = props[kCGImagePropertyMakerAppleDictionary] as? [String: Any] {
    stillID = maker["17"] as? String
}

let asset = AVURLAsset(url: URL(fileURLWithPath: args[2]))
var movieID: String?
for item in try await asset.loadMetadata(for: .quickTimeMetadata)
where item.identifier?.rawValue == "mdta/com.apple.quicktime.content.identifier" {
    movieID = try await item.load(.stringValue)
}

let video = try await asset.loadTracks(withMediaType: .video).first!
let fps = try await video.load(.nominalFrameRate)
var report: [String: Any] = [
    "still_id": stillID ?? NSNull(), "movie_id": movieID ?? NSNull(),
    "ids_match": stillID != nil && stillID == movieID,
    "codec": CMFormatDescriptionGetMediaSubType(try await video.load(.formatDescriptions).first!) == kCMVideoCodecType_HEVC
        ? "hevc" : "other",
    "fps": fps, "size": [try await video.load(.naturalSize).width, try await video.load(.naturalSize).height],
    "seconds": try await asset.load(.duration).seconds,
]
var tracks: [[String: Any]] = []
for track in try await asset.loadTracks(withMediaType: .metadata) {
    let ids = (try await track.load(.formatDescriptions)).flatMap {
        (CMMetadataFormatDescriptionGetIdentifiers($0) as? [String]) ?? []
    }
    let refs = try await track.loadAssociatedTracks(ofType: .metadataReferent).map(\.trackID)
    var info: [String: Any] = ["identifiers": ids, "refers_to_video": refs.contains(video.trackID)]
    if ids.contains("mdta/com.apple.quicktime.still-image-time") {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        reader.add(output)
        let adaptor = AVAssetReaderOutputMetadataAdaptor(assetReaderTrackOutput: output)
        reader.startReading()
        if let group = adaptor.nextTimedMetadataGroup() {
            info["still_time"] = group.timeRange.start.seconds
            info["still_timescale"] = group.timeRange.start.timescale
        }
        reader.cancelReading()
    }
    tracks.append(info)
}
report["metadata_tracks"] = tracks
print(String(data: try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]), encoding: .utf8)!)
