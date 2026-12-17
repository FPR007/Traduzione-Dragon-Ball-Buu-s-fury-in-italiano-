"""Uso: python applica.py originale.gba Buu_IT.txt gioco_IT.gba"""
import hashlib,sys,struct
from pathlib import Path
import buus_fury_text_tool as t
def build(src,txt,dest):
 r=bytearray(src.read_bytes())
 assert hashlib.sha256(r).hexdigest()=='15df2fbbe072cc5d28a699ae9af9c56657e290cdb47c92e57d6ce14a01be4b64', 'Usa la ROM originale'
 if dest.resolve() in (src.resolve(),txt.resolve()):raise ValueError('Scegli un file di destinazione diverso')
 banks=[bytearray()]
 records=[]
 for line in txt.read_text(encoding='utf-8-sig').splitlines():
  if not line or line.startswith('#'):continue
  kind,idx,s=line.split(' ',2)
  u=t.parse_rendered_text(s)
  if 0 in u:raise ValueError(line)
  if kind=='RAW':
   pos=t.RAW_TABLE_START+4*int(idx)
   old=t.gba_to_off(struct.unpack_from('<I',r,pos)[0])
   if u!=t.read_zero_terminated_units(r,old)[0]:
    ptr=t.append_aligned(r,t.units_to_utf16le(u,True))
    struct.pack_into('<I',r,pos,t.GBA_BASE+ptr)
  elif kind=='DIALOG':
   pos=int(idx,16)
   if not (0x77c544<=pos<=0x79bf2b and r[pos-2] in (5,6) and 0<len(u)<2048):raise ValueError(line)
   blob=t.units_to_utf16le(u)
   if len(banks[-1])+len(blob)>60000:banks.append(bytearray())
   v=(len(u)<<21)|t.text_ref_value(len(banks)-1,len(banks[-1]))
   struct.pack_into('<I',r,pos,v)
   banks[-1].extend(blob)
  else:raise ValueError(line)
  records.append((kind,pos,u))
 if len(records)!=4200 or len(set((k,p)for k,p,u in records))!=4200 or len(banks)>7:raise ValueError('Controlla numero di righe e spazio disponibile')
 t.repack_changed_comp_banks_in_original_table(r,{i:bytes(x) for i,x in enumerate(banks)})
 dec=[b['dec']for b in t.get_comp_bank_info(bytes(r))]
 for k,pos,u in records:
  v=struct.unpack_from('<I',r,pos)[0]
  if k=='RAW':assert t.read_zero_terminated_units(r,t.gba_to_off(v))[0]==u
  else:
   x=(v>>6&32767)*2
   assert dec[v&63][x:x+2*(v>>21)]==t.units_to_utf16le(u)
 assert len(r)<=0x1000000
 r.extend(b'\xff'*(0x1000000-len(r)))
 dest.write_bytes(r)
 print('4200 testi verificati.',dest)
if __name__=='__main__':build(*map(Path,sys.argv[1:]))
