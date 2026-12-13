using System;
using System.IO;
using System.Diagnostics;
class Studio {
 static void Main(string[] args){
   Directory.SetCurrentDirectory(AppDomain.CurrentDomain.BaseDirectory);
   var p=new ProcessStartInfo(Path.GetFullPath(@"rt\python.exe"),"-B studio.py"+(Array.IndexOf(args,"--headless")>=0?" --headless":""));
   p.UseShellExecute=false;
   Process.Start(p).WaitForExit();
 }
}
