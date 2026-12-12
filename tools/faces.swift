// faces: 사진 속 얼굴 위치를 macOS Vision으로 찾는다 (후보 채점에서 얼굴 변형을 재는 데 쓴다).
//
//   faces <image>
//   stdout: {"width":W,"height":H,"faces":[[left,top,right,bottom], ...]}  (픽셀, 위쪽 원점)

import Foundation
import ImageIO
import Vision

let args = CommandLine.arguments
guard args.count == 2 else {
    FileHandle.standardError.write("usage: faces <image>\n".data(using: .utf8)!)
    exit(2)
}
guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[1]) as CFURL, nil),
      let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
    FileHandle.standardError.write("cannot read \(args[1])\n".data(using: .utf8)!)
    exit(1)
}
let width = image.width, height = image.height
let request = VNDetectFaceRectanglesRequest()
try VNImageRequestHandler(cgImage: image).perform([request])

// Vision의 정규화 좌표(아래쪽 원점) -> 픽셀(위쪽 원점)
let boxes: [[Int]] = (request.results ?? []).map { face in
    let b = face.boundingBox
    return [Int(b.minX * Double(width)), Int((1 - b.maxY) * Double(height)),
            Int(b.maxX * Double(width)), Int((1 - b.minY) * Double(height))]
}
let json = try JSONSerialization.data(withJSONObject: ["width": width, "height": height, "faces": boxes])
print(String(data: json, encoding: .utf8)!)
