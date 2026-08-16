function digest = sha256_file(fileName)
%SHA256_FILE Return the lowercase SHA-256 digest of a file.
fileId = fopen(fileName,'rb');
if fileId < 0, error('SiCEV:HashOpen','Cannot open %s.',fileName); end
cleanup = onCleanup(@() fclose(fileId));
data = fread(fileId,Inf,'*uint8');
messageDigest = java.security.MessageDigest.getInstance('SHA-256');
messageDigest.update(typecast(data,'int8'));
bytes = typecast(messageDigest.digest(),'uint8');
digest = lower(reshape(dec2hex(bytes,2).',1,[]));
end
