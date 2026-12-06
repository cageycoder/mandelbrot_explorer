# make_ico.ps1 -- assemble mandel.ico (256/48/32/16) from icon_512.png.
#
# Why a script instead of a tool: a .ico is just a small container we can write by
# hand (no ImageMagick, nothing to install):
#   ICONDIR header            : 6 bytes  (reserved=0, type=1, count=N)
#   ICONDIRENTRY, one per size: 16 bytes (w, h, colors, planes, bpp, size, offset)
#   payloads                    : one image per entry, back to back
# 256x256 is stored PNG-compressed (the Vista+ convention, keeps the file small);
# the smaller sizes use the classic BMP layout (BITMAPINFOHEADER + BGRA rows
# bottom-up + 1-bit AND mask) for maximum compatibility with old shell code.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$dir     = $PSScriptRoot
$srcPath = Join-Path $dir "icon_512.png"
$outPath = Join-Path $dir "mandel.ico"

$src = [System.Drawing.Image]::FromFile($srcPath)
try {
    $sizes   = @(256, 48, 32, 16)
    $entries = @()
    foreach ($s in $sizes) {
        # High-quality downscale from the 512 master.
        $bmp = New-Object System.Drawing.Bitmap $s, $s
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $g.SmoothingMode     = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
        $g.PixelOffsetMode   = [System.Drawing.Drawing2D.PixelOffsetMode]::Half
        $g.DrawImage($src, 0, 0, $s, $s)
        $g.Dispose()

        # Raw 32bpp ARGB pixels (BGRA byte order), top-down.
        $rect   = New-Object System.Drawing.Rectangle 0, 0, $s, $s
        $locked = $bmp.LockBits($rect, [System.Drawing.Imaging.ImageLockMode]::ReadOnly,
                                [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
        $stride = $locked.Stride
        $buf    = New-Object byte[] ($stride * $s)
        [System.Runtime.InteropServices.Marshal]::Copy($locked.Scan0, $buf, 0, $buf.Length)
        $bmp.UnlockBits($locked)

        if ($s -eq 256) {
            # 256x256: store PNG-compressed.
            $ms = New-Object System.IO.MemoryStream
            $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
            $payload = $ms.ToArray()
        } else {
            # <256: classic BMP entry.
            $ms = New-Object System.IO.MemoryStream
            $bw = New-Object System.IO.BinaryWriter($ms)
            $bw.Write([uint32]40)      # biSize
            $bw.Write([int32]$s)       # biWidth
            $bw.Write([int32](2*$s))   # biHeight (image + AND mask, ICO convention)
            $bw.Write([uint16]1)       # planes
            $bw.Write([uint16]32)      # bits per pixel
            $bw.Write([uint32]0)       # BI_RGB (uncompressed)
            $bw.Write([uint32]0)       # biSizeImage (0 is fine for BI_RGB)
            $bw.Write([int32]0)        # biXPelsPerMeter
            $bw.Write([int32]0)        # biYPelsPerMeter
            $bw.Write([uint32]0)       # biClrUsed
            $bw.Write([uint32]0)       # biClrImportant
            # Pixels bottom-up; force opacity because the source render is opaque.
            for ($y = $s - 1; $y -ge 0; $y--) {
                $row = $y * $stride
                for ($x = 0; $x -lt $s; $x++) {
                    $p = $row + $x * 4
                    $bw.Write($buf[$p]); $bw.Write($buf[$p+1]); $bw.Write($buf[$p+2]); $bw.Write([byte]255)
                }
            }
            # AND mask: all zeros (the render is fully opaque), rows padded to 4 bytes.
            $maskRowBytes = [int]([Math]::Ceiling($s / 32.0)) * 4
            $bw.Write((New-Object byte[] ($maskRowBytes * $s)))
            $payload = $ms.ToArray()
        }
        $bmp.Dispose()
        $entries += [pscustomobject]@{ Size = $s; Data = $payload }
    }

    # ICO container.
    $out = New-Object System.IO.MemoryStream
    $bw  = New-Object System.IO.BinaryWriter($out)
    $bw.Write([uint16]0)              # reserved
    $bw.Write([uint16]1)              # type: icon
    $bw.Write([uint16]$entries.Count) # image count
    $offset = 6 + 16 * $entries.Count
    foreach ($e in $entries) {
        $w = [byte]($e.Size % 256)    # 0 in the field means 256
        $bw.Write($w); $bw.Write($w)  # width, height (0 = 256)
        $bw.Write([byte]0)            # palette color count
        $bw.Write([byte]0)            # reserved
        $bw.Write([uint16]1)          # planes
        $bw.Write([uint16]32)         # bits per pixel
        $bw.Write([uint32]$e.Data.Length)
        $bw.Write([uint32]$offset)
        $offset += $e.Data.Length
    }
    foreach ($e in $entries) { $bw.Write($e.Data) }
    [System.IO.File]::WriteAllBytes($outPath, $out.ToArray())
} finally {
    $src.Dispose()
}
Get-Item $outPath | Format-List Name, Length, LastWriteTime
